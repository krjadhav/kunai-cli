//! Behavioral tests for the policy kernel: lifecycle, budgets, circuits,
//! approvals, loop detection, dependencies, retries, suspension,
//! cancellation, replay, and crash reconciliation.

use kunai_policy::*;

fn config() -> PolicyConfig {
    PolicyConfig::for_harness(false, 8)
}

fn propose(id: u64, tool: &str, args: &str) -> KernelEvent {
    KernelEvent::Propose {
        id,
        kind: ActionKind::Tool,
        tool: tool.to_string(),
        arguments: args.to_string(),
        idempotent: tool != "bash",
        deps: Vec::new(),
    }
}

fn provider(id: u64) -> KernelEvent {
    // Distinct arguments per request, mirroring the driver: each provider
    // request carries its turn state, so fingerprints differ and loop
    // detection does not shadow the circuit breaker in these tests.
    KernelEvent::Propose {
        id,
        kind: ActionKind::Provider,
        tool: "provider".to_string(),
        arguments: id.to_string(),
        idempotent: true,
        deps: Vec::new(),
    }
}

fn ok(id: u64) -> KernelEvent {
    KernelEvent::Outcome { id, ok: true, error: None, summary: None }
}

fn err(id: u64, msg: &str) -> KernelEvent {
    KernelEvent::Outcome {
        id,
        ok: false,
        error: Some(msg.to_string()),
        summary: None,
    }
}

#[test]
fn lifecycle_and_terminal_closure() {
    let mut k = Kernel::new(config());
    assert_eq!(k.status(), AgentStatus::Queued);
    k.handle(KernelEvent::Start);
    assert_eq!(k.status(), AgentStatus::Running);
    // Run a trivial happy path to completion.
    k.handle(provider(1));
    k.handle(ok(1));
    k.handle(propose(2, "finish", r#"{"summary":"done"}"#));
    k.handle(KernelEvent::Outcome {
        id: 2,
        ok: true,
        error: None,
        summary: Some("done".to_string()),
    });
    let r = k.handle(KernelEvent::RequestStop);
    assert_eq!(r.status, AgentStatus::Completed);
    assert_eq!(k.stop_reason(), StopReason::Finished);
    assert_eq!(k.finish_summary(), "done");
    // Terminal: everything is frozen from here; proposals are refused with
    // no effects and the state does not move at all.
    let fp_before = k.budget().total_remaining();
    let r = k.handle(provider(99));
    assert_eq!(r.status, AgentStatus::Completed);
    assert!(r.verdict.is_none());
    assert!(r.effects.is_empty());
    k.handle(KernelEvent::Suspend);
    k.handle(KernelEvent::Cancel);
    k.handle(KernelEvent::Heartbeat { now_ms: 1_000_000 });
    let r = k.handle(KernelEvent::RequestStop);
    assert_eq!(r.status, AgentStatus::Completed);
    assert_eq!(k.budget().total_remaining(), fp_before);
}

#[test]
fn mandatory_completion_blocks_stop_until_work_drains() {
    let mut k = Kernel::new(config());
    k.handle(KernelEvent::Start);
    let r = k.handle(provider(1));
    assert_eq!(r.verdict, Some(Verdict::Approved { id: 1 }));
    // RequestStop refused while the provider request is unresolved.
    let r = k.handle(KernelEvent::RequestStop);
    assert_eq!(r.status, AgentStatus::Running, "must not stop with open actions");
    assert_eq!(r.open_actions, 1);
    k.handle(ok(1));
    k.handle(KernelEvent::ModelDone);
    let r = k.handle(KernelEvent::RequestStop);
    assert_eq!(r.status, AgentStatus::Completed);
    assert_eq!(k.stop_reason(), StopReason::ModelStopped);
}

#[test]
fn budget_exhaustion_halts_cleanly() {
    let mut cfg = config();
    cfg.budget.turns = 1;
    cfg.budget.provider_requests = 1;
    let mut k = Kernel::new(cfg);
    k.handle(KernelEvent::Start);
    k.handle(provider(1));
    k.handle(ok(1));
    let r = k.handle(provider(2));
    assert_eq!(
        r.verdict,
        Some(Verdict::Denied { id: 2, reason: DenyReason::BudgetExhausted })
    );
    assert_eq!(r.halt, Some(HaltSignal::BudgetExhausted));
    assert!(r.effects.is_empty());
    let r = k.handle(KernelEvent::RequestStop);
    assert_eq!(r.status, AgentStatus::Completed);
    assert_eq!(k.stop_reason(), StopReason::BudgetExhausted);
}

#[test]
fn circuit_breaker_rejects_while_open() {
    let mut k = Kernel::new(config());
    k.handle(KernelEvent::Start);
    for id in 1..=3 {
        k.handle(provider(id));
        k.handle(err(id, "transient connection reset"));
    }
    // Three consecutive provider failures: breaker opens.
    let r = k.handle(provider(4));
    assert_eq!(
        r.verdict,
        Some(Verdict::Denied { id: 4, reason: DenyReason::CircuitOpen })
    );
    assert!(r.effects.is_empty());
    // Cooldown elapses; half-open probe is admitted.
    k.handle(KernelEvent::Heartbeat { now_ms: 60_000 });
    let r = k.handle(provider(5));
    assert_eq!(r.verdict, Some(Verdict::Approved { id: 5 }));
    // Probe failure re-opens immediately.
    k.handle(err(5, "transient connection reset"));
    let r = k.handle(provider(6));
    assert_eq!(
        r.verdict,
        Some(Verdict::Denied { id: 6, reason: DenyReason::CircuitOpen })
    );
    // Probe success closes the breaker.
    k.handle(KernelEvent::Heartbeat { now_ms: 120_000 });
    k.handle(provider(7));
    k.handle(ok(7));
    let r = k.handle(provider(8));
    assert_eq!(r.verdict, Some(Verdict::Approved { id: 8 }));
}

#[test]
fn approval_integrity_binds_nonce_id_and_fingerprint() {
    let mut cfg = config();
    cfg.permissions.require_approval.push("write_file".to_string());
    let mut k = Kernel::new(cfg);
    k.handle(KernelEvent::Start);
    let r = k.handle(propose(1, "write_file", r#"{"path":"a.txt"}"#));
    let (nonce, fp) = match r.verdict {
        Some(Verdict::RequireApproval { id: 1, nonce, fingerprint }) => (nonce, fingerprint),
        other => panic!("expected RequireApproval, got {other:?}"),
    };
    assert!(r.effects.is_empty(), "no execution before approval");
    // Wrong fingerprint: mismatch, nothing executes, approval stays pending.
    let r = k.handle(KernelEvent::DecideApproval { nonce, id: 1, fingerprint: fp ^ 1, granted: true });
    assert_eq!(r.approval, Some(ApprovalOutcome::Mismatch));
    assert!(r.effects.is_empty());
    // Wrong nonce: mismatch.
    let r = k.handle(KernelEvent::DecideApproval { nonce: nonce + 1, id: 1, fingerprint: fp, granted: true });
    assert_eq!(r.approval, Some(ApprovalOutcome::Mismatch));
    // Rejection: denied, consumes the approval.
    let r = k.handle(KernelEvent::DecideApproval { nonce, id: 1, fingerprint: fp, granted: false });
    assert_eq!(r.approval, Some(ApprovalOutcome::Rejected));
    // Granting now must fail: the nonce is single-use.
    let r = k.handle(KernelEvent::DecideApproval { nonce, id: 1, fingerprint: fp, granted: true });
    assert_eq!(r.approval, Some(ApprovalOutcome::Mismatch));

    // Fresh approval, granted correctly: executes exactly once.
    let r = k.handle(propose(2, "write_file", r#"{"path":"a.txt"}"#));
    let (nonce2, fp2) = match r.verdict {
        Some(Verdict::RequireApproval { nonce, fingerprint, .. }) => (nonce, fingerprint),
        other => panic!("expected RequireApproval, got {other:?}"),
    };
    assert_eq!(fp, fp2, "same action fingerprints identically");
    let r = k.handle(KernelEvent::DecideApproval { nonce: nonce2, id: 2, fingerprint: fp2, granted: true });
    assert_eq!(r.approval, Some(ApprovalOutcome::Granted));
    assert_eq!(r.verdict, Some(Verdict::Approved { id: 2 }));
    assert_eq!(r.effects.len(), 1);
}

#[test]
fn loop_detection_rejects_rutting_proposals() {
    let mut k = Kernel::new(config()); // max_repeats = 4
    k.handle(KernelEvent::Start);
    for id in 1..=4 {
        let r = k.handle(propose(id, "read_file", r#"{"path":"a.txt"}"#));
        assert_eq!(r.verdict, Some(Verdict::Approved { id }), "admission {id}");
        k.handle(ok(id));
    }
    let r = k.handle(propose(5, "read_file", r#"{"path":"a.txt"}"#));
    match r.verdict {
        Some(Verdict::RejectedLoop { id: 5, seen: 4, .. }) => {}
        other => panic!("expected RejectedLoop, got {other:?}"),
    }
    // A different argument is a different action.
    let r = k.handle(propose(6, "read_file", r#"{"path":"b.txt"}"#));
    assert_eq!(r.verdict, Some(Verdict::Approved { id: 6 }));
}

#[test]
fn dependencies_gate_admission() {
    let mut k = Kernel::new(config());
    k.handle(KernelEvent::Start);
    let mut ev = propose(2, "read_file", r#"{"path":"a.txt"}"#);
    if let KernelEvent::Propose { deps, .. } = &mut ev {
        deps.push(1);
    }
    let r = k.handle(ev);
    match r.verdict {
        Some(Verdict::Deferred { id: 2, missing }) => assert_eq!(missing, vec![1]),
        other => panic!("expected Deferred, got {other:?}"),
    }
    // Satisfy the dependency.
    k.handle(propose(1, "write_file", r#"{"path":"a.txt","content":"x"}"#));
    k.handle(ok(1));
    let r = k.handle(propose(3, "read_file", r#"{"path":"a.txt"}"#));
    assert_eq!(r.verdict, Some(Verdict::Approved { id: 3 }), "independent action unaffected");
    // A failed dependency never satisfies.
    k.handle(propose(4, "write_file", r#"{"path":"b.txt","content":"x"}"#));
    k.handle(err(4, "disk quota exceeded"));
    let mut ev = propose(5, "read_file", r#"{"path":"b.txt"}"#);
    if let KernelEvent::Propose { deps, .. } = &mut ev {
        deps.push(4);
    }
    let r = k.handle(ev);
    assert!(matches!(r.verdict, Some(Verdict::Deferred { id: 5, .. })));
}

#[test]
fn bounded_retries_with_typed_classes() {
    let mut cfg = config();
    cfg.circuit.failure_threshold = 100; // keep the breaker out of this test
    let mut k = Kernel::new(cfg);
    k.handle(KernelEvent::Start);
    k.handle(propose(1, "read_file", r#"{"path":"a.txt"}"#));
    // Transient failure: retried once (max_attempts_per_action = 2). The
    // verdict's `attempt` names the upcoming execution number.
    let r = k.handle(err(1, "transient connection reset"));
    match r.verdict {
        Some(Verdict::Retry { id: 1, attempt: 1, delay_ms }) => {
            assert!(delay_ms > 0 && delay_ms <= 4_000);
        }
        other => panic!("expected Retry, got {other:?}"),
    }
    // Permanent failure: no retry.
    let r = k.handle(err(1, "disk quota exceeded"));
    assert!(r.verdict.is_none(), "permanent errors are not retried");
    // Permission errors: no retry.
    k.handle(propose(2, "read_file", r#"{"path":"a.txt"}"#));
    let r = k.handle(err(2, "error: path escapes workspace root: ../x"));
    assert!(r.verdict.is_none());
    // Timeout errors do retry.
    k.handle(propose(3, "read_file", r#"{"path":"a.txt"}"#));
    let r = k.handle(err(3, "bash: timed out"));
    assert!(matches!(r.verdict, Some(Verdict::Retry { id: 3, .. })));
}

#[test]
fn suspension_and_cancellation_are_event_driven() {
    let mut k = Kernel::new(config());
    k.handle(KernelEvent::Start);
    k.handle(KernelEvent::Suspend);
    let r = k.handle(propose(1, "read_file", "{}"));
    assert_eq!(
        r.verdict,
        Some(Verdict::Denied { id: 1, reason: DenyReason::Suspended })
    );
    assert!(r.effects.is_empty(), "suspension admits no execution");
    k.handle(KernelEvent::Resume);
    let r = k.handle(propose(1, "read_file", "{}"));
    assert_eq!(r.verdict, Some(Verdict::Approved { id: 1 }));
    // Cancel: open work drains, then the run is Cancelled.
    k.handle(KernelEvent::Cancel);
    let r = k.handle(propose(2, "read_file", "{}"));
    assert_eq!(
        r.verdict,
        Some(Verdict::Denied { id: 2, reason: DenyReason::Cancelled })
    );
    assert_eq!(k.status(), AgentStatus::Cancelling);
    k.handle(ok(1));
    assert_eq!(k.status(), AgentStatus::Cancelled);
    assert_eq!(k.stop_reason(), StopReason::Cancelled);
}

#[test]
fn replay_reconstructs_state_exactly() {
    let mut k = Kernel::new(config());
    let mut journal: Vec<KernelEvent> = Vec::new();
    let step = |k: &mut Kernel, journal: &mut Vec<KernelEvent>, ev: KernelEvent| -> KernelResponse {
        journal.push(ev.clone());
        k.handle(ev)
    };
    step(&mut k, &mut journal, KernelEvent::Start);
    step(&mut k, &mut journal, KernelEvent::Heartbeat { now_ms: 1_000 });
    step(&mut k, &mut journal, provider(1));
    step(&mut k, &mut journal, ok(1));
    step(&mut k, &mut journal, propose(2, "write_file", r#"{"path":"a","content":"x"}"#));
    step(&mut k, &mut journal, ok(2));
    // "Crash": discard k, replay from the journal.
    let mut k2 = replay(config(), &journal);
    assert_eq!(k, k2, "replayed kernel equals the original");
    // Both continue identically.
    let extra = propose(3, "finish", r#"{"summary":"s"}"#);
    journal.push(extra.clone());
    let r1 = k.handle(extra.clone());
    let r2 = k2.handle(extra);
    assert_eq!(r1, r2);
    let extra = ok(3);
    journal.push(extra.clone());
    assert_eq!(k.handle(extra.clone()), k2.handle(extra));
    // And a second replay including the new events agrees too.
    let k3 = replay(config(), &journal);
    assert_eq!(k, k3);
}

#[test]
fn reconcile_never_reruns_non_idempotent_actions() {
    let mut k = Kernel::new(PolicyConfig::for_harness(true, 8));
    k.handle(KernelEvent::Start);
    k.handle(propose(1, "write_file", r#"{"path":"a","content":"x"}"#));
    k.handle(propose(2, "bash", r#"{"command":"rm -rf build"}"#));
    // "Crash" mid-flight: both actions still Running. Idempotent actions are
    // re-planned; the bash action is marked UnknownOutcome and never re-run.
    let effects = k.reconcile();
    assert_eq!(effects.len(), 1);
    assert_eq!(effects[0].id, 1);
    let recs = k.scheduler().actions();
    let get = |id: u64| recs.iter().find(|r| r.id == id).unwrap().status;
    assert_eq!(get(1), ActionStatus::Running, "idempotent action re-planned");
    assert_eq!(get(2), ActionStatus::UnknownOutcome);
    // Each reconcile re-plans still-running idempotent work: a second crash
    // mid-re-execution must be recoverable the same way.
    assert_eq!(k.reconcile().len(), 1);
}

#[test]
fn heartbeat_charges_wall_clock_once_per_instant() {
    let mut cfg = config();
    cfg.budget.wall_ms = 500;
    let mut k = Kernel::new(cfg);
    k.handle(KernelEvent::Start);
    k.handle(KernelEvent::Heartbeat { now_ms: 200 });
    assert_eq!(k.budget().remaining(Resource::WallMs), 300);
    // Retrograde heartbeats are ignored (monotonic clock assumption).
    k.handle(KernelEvent::Heartbeat { now_ms: 100 });
    assert_eq!(k.budget().remaining(Resource::WallMs), 300);
    k.handle(KernelEvent::Heartbeat { now_ms: 700 });
    assert_eq!(k.budget().remaining(Resource::WallMs), 0);
    let r = k.handle(KernelEvent::Heartbeat { now_ms: 800 });
    assert_eq!(r.halt, Some(HaltSignal::BudgetExhausted));
    // Provider proposals stop: budget denial, not a crash.
    let r = k.handle(provider(1));
    assert_eq!(
        r.verdict,
        Some(Verdict::Denied { id: 1, reason: DenyReason::BudgetExhausted })
    );
}

#[test]
fn provider_failure_fails_the_run() {
    let mut k = Kernel::new(config());
    k.handle(KernelEvent::Start);
    k.handle(provider(1));
    k.handle(err(1, "HTTP 500: internal error"));
    let r = k.handle(KernelEvent::RequestStop);
    assert_eq!(r.status, AgentStatus::Failed);
    assert_eq!(k.stop_reason(), StopReason::Failed);
}

#[test]
fn capability_grant_denies_tools_outside_the_grant() {
    let mut cfg = config();
    let mut g = CapGrant::empty();
    g.push(ToolCap::new("read_file"));
    g.push(ToolCap::new("finish"));
    cfg.caps = Some(g);
    let mut k = Kernel::new(cfg);
    k.handle(KernelEvent::Start);

    // A granted tool admits normally (verdict is Approved, effect emitted).
    let r_in = k.handle(propose(1, "read_file", "{\"path\":\"a\"}"));
    match r_in.verdict.unwrap() {
        Verdict::Approved { id } => assert_eq!(id, 1),
        v => panic!("expected Approved for granted tool, got {:?}", v),
    }
    assert_eq!(r_in.effects.len(), 1);

    // An ungranted tool is denied by the capability gate, with no effect.
    let r_out = k.handle(propose(2, "write_file", "{\"path\":\"b\"}"));
    match r_out.verdict.unwrap() {
        Verdict::Denied { id, reason } => {
            assert_eq!(id, 2);
            assert_eq!(reason, DenyReason::CapabilityNotGranted);
        }
        v => panic!("expected Denied for ungranted tool, got {:?}", v),
    }
    assert!(r_out.effects.is_empty(),
            "ungranted tool must emit no effect");
}

#[test]
fn capability_quota_exhausts_distinctly_from_budget() {
    let mut cfg = config();
    let mut g = CapGrant::empty();
    g.push(ToolCap::with_max_calls("read_file", 2));
    g.push(ToolCap::new("finish"));
    cfg.caps = Some(g);
    let mut k = Kernel::new(cfg);
    k.handle(KernelEvent::Start);

    // Admit twice: both succeed under the quota.
    for i in 1..=2 {
        let r = k.handle(propose(i, "read_file", &format!("{{\"n\":{i}}}")));
        match r.verdict.unwrap() {
            Verdict::Approved { id } => assert_eq!(id, i),
            v => panic!("admission {i} should be Approved, got {:?}", v),
        }
        k.handle(ok(i));
    }

    // Third call bumps into the per-tool quota, not the global budget.
    let r = k.handle(propose(3, "read_file", "{\"n\":3}"));
    match r.verdict.unwrap() {
        Verdict::Denied { id, reason } => {
            assert_eq!(id, 3);
            assert_eq!(reason, DenyReason::CapabilityQuotaExhausted);
        }
        v => panic!("over-quota admission should be Denied, got {:?}", v),
    }
}

#[test]
fn capability_grant_absent_preserves_legacy_behaviour() {
    // caps = None must leave the permission gate unchanged: the default
    // builtin permission set admits read_file and denies bash-when-off.
    let cfg = config();
    assert!(cfg.caps.is_none());
    let mut k = Kernel::new(cfg);
    k.handle(KernelEvent::Start);

    let r = k.handle(propose(1, "read_file", "{}"));
    assert!(matches!(r.verdict, Some(Verdict::Approved { .. })));

    let r = k.handle(propose(2, "bash", "{\"command\":\"ls\"}"));
    assert!(matches!(
        r.verdict,
        Some(Verdict::Denied { reason: DenyReason::Permission, .. })
    ));
}

#[test]
fn capability_grant_quota_is_rebuilt_by_replay() {
    // Replay must count admitted tool calls so the cap ledger is
    // reconstructed on crash recovery.
    let mut cfg = config();
    let mut g = CapGrant::empty();
    g.push(ToolCap::with_max_calls("read_file", 2));
    g.push(ToolCap::new("finish"));
    cfg.caps = Some(g);

    let events = vec![
        KernelEvent::Start,
        propose(1, "read_file", "{\"n\":1}"),
        ok(1),
        propose(2, "read_file", "{\"n\":2}"),
        ok(2),
        propose(3, "read_file", "{\"n\":3}"),
    ];
    let k = replay(cfg, &events);
    let rec = k.scheduler().actions().iter().find(|a| a.id == 3).unwrap();
    assert_eq!(rec.status, ActionStatus::Denied);
}

#[test]
fn terminal_actions_drop_retained_arguments_open_actions_keep_them() {
    // Every terminal path releases the payload; every path that can still
    // re-emit an effect (retry, approval, reconcile) retains it verbatim.
    let big = "x".repeat(4_096);
    let retained = |k: &Kernel, id: u64| {
        k.scheduler()
            .actions()
            .iter()
            .find(|a| a.id == id)
            .map(|a| (a.status, a.arguments.len(), a.arguments.capacity()))
            .unwrap()
    };

    let mut cfg = config();
    cfg.circuit.failure_threshold = 100;
    cfg.permissions
        .require_approval
        .push("edit_file".to_string());
    let mut k = Kernel::new(cfg.clone());
    let mut journal = vec![KernelEvent::Start];
    k.handle(KernelEvent::Start);
    let mut drive = |k: &mut Kernel, journal: &mut Vec<KernelEvent>, ev: KernelEvent| {
        journal.push(ev.clone());
        k.handle(ev)
    };

    // CompletedOk: dropped, capacity included.
    drive(&mut k, &mut journal, propose(1, "write_file", &big));
    assert_eq!(retained(&k, 1), (ActionStatus::Running, 4_096, 4_096));
    drive(&mut k, &mut journal, ok(1));
    assert_eq!(retained(&k, 1), (ActionStatus::CompletedOk, 0, 0));

    // Retry keeps the payload (effect re-emitted verbatim); the terminal
    // failure after it drops it.
    drive(&mut k, &mut journal, propose(2, "write_file", &big));
    let r = drive(&mut k, &mut journal, err(2, "transient connection reset"));
    assert!(matches!(r.verdict, Some(Verdict::Retry { id: 2, .. })));
    assert_eq!(r.effects[0].arguments, big);
    assert_eq!(retained(&k, 2).1, 4_096);
    drive(&mut k, &mut journal, err(2, "disk quota exceeded"));
    assert_eq!(retained(&k, 2), (ActionStatus::CompletedErr, 0, 0));

    // Denied at proposal (bash gated off): inserted terminal, dropped.
    let r = drive(&mut k, &mut journal, propose(3, "bash", &big));
    assert!(matches!(
        r.verdict,
        Some(Verdict::Denied {
            reason: DenyReason::Permission,
            ..
        })
    ));
    assert_eq!(retained(&k, 3), (ActionStatus::Denied, 0, 0));

    // AwaitingApproval retains; rejection drops.
    let r = drive(&mut k, &mut journal, propose(4, "edit_file", &big));
    let (nonce, fp) = match r.verdict {
        Some(Verdict::RequireApproval {
            nonce, fingerprint, ..
        }) => (nonce, fingerprint),
        other => panic!("expected RequireApproval, got {other:?}"),
    };
    assert_eq!(retained(&k, 4).1, 4_096);
    drive(
        &mut k,
        &mut journal,
        KernelEvent::DecideApproval {
            nonce,
            id: 4,
            fingerprint: fp,
            granted: false,
        },
    );
    assert_eq!(retained(&k, 4), (ActionStatus::Denied, 0, 0));

    // Granted approval still emits the full payload.
    let r = drive(&mut k, &mut journal, propose(5, "edit_file", &big));
    let (nonce, fp) = match r.verdict {
        Some(Verdict::RequireApproval {
            nonce, fingerprint, ..
        }) => (nonce, fingerprint),
        other => panic!("expected RequireApproval, got {other:?}"),
    };
    let r = drive(
        &mut k,
        &mut journal,
        KernelEvent::DecideApproval {
            nonce,
            id: 5,
            fingerprint: fp,
            granted: true,
        },
    );
    assert_eq!(r.effects[0].arguments, big);
    drive(&mut k, &mut journal, ok(5));
    assert_eq!(retained(&k, 5), (ActionStatus::CompletedOk, 0, 0));

    // Loop detection survives the drop: fingerprint is retained, so the
    // (max_repeats + 1)-th identical proposal is still rejected even
    // though every earlier copy of the payload is gone. (Ids 1, 2, 5
    // admitted write/edit variants; use a fresh identical pair count via
    // read_file with the same payload.)
    for id in 10..14 {
        let r = drive(&mut k, &mut journal, propose(id, "read_file", &big));
        assert_eq!(r.verdict, Some(Verdict::Approved { id }));
        drive(&mut k, &mut journal, ok(id));
        assert_eq!(retained(&k, id).1, 0);
    }
    let r = drive(&mut k, &mut journal, propose(14, "read_file", &big));
    assert!(matches!(
        r.verdict,
        Some(Verdict::RejectedLoop {
            id: 14,
            seen: 4,
            ..
        })
    ));
    assert_eq!(retained(&k, 14), (ActionStatus::Denied, 0, 0));

    // Replay from the journal reconstructs the exact (dropped) state,
    // and reconcile after replay still re-emits open work verbatim.
    drive(&mut k, &mut journal, propose(20, "write_file", &big));
    let mut k2 = replay(cfg, &journal);
    assert_eq!(k, k2, "replayed kernel equals the original");
    let effects = k2.reconcile();
    assert_eq!(effects.len(), 1);
    assert_eq!(effects[0].id, 20);
    assert_eq!(effects[0].arguments, big);
}
