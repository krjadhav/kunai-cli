//! Property-based trace tests: seeded pseudo-random event sequences with
//! invariant checks after every single event, plus replay-equivalence checks
//! at random checkpoints. The seed is fixed, so failures reproduce exactly;
//! bump `SEED` to explore new traces.
//!
//! Invariants asserted (all proved formally in `verif/`):
//!   I1  budget: total_remaining never increases
//!   I2  terminal closure: once terminal, status never changes again and
//!       no verdict/effects are ever produced
//!   I3  effects only on admission: non-empty effects ⟺ Approved/Retry
//!   I4  denial safety: Denied/Deferred/RequireApproval/RejectedLoop carry
//!       no effects
//!   I5  replay equivalence: replay(journal) == live kernel at any point
//!   I6  completion honesty: stop_reason Finished ⟹ saw_finish

use kunai_policy::*;

const SEED: u64 = 0x5eed_c0de_1234_5678;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn random_event(rng: &mut Rng, next_id: &mut u64, max_id: u64) -> KernelEvent {
    match rng.below(100) {
        // The alphabet is weighted so interesting interleavings dominate:
        // work gets proposed, reported, and occasionally lifecycle events
        // fire.
        0..=44 => {
            let id = *next_id;
            *next_id += 1;
            if rng.below(4) == 0 {
                KernelEvent::Propose {
                    id,
                    kind: ActionKind::Provider,
                    tool: "provider".into(),
                    arguments: id.to_string(),
                    idempotent: true,
                    deps: Vec::new(),
                }
            } else {
                let tool = match rng.below(5) {
                    0 => "read_file",
                    1 => "write_file",
                    2 => "edit_file",
                    3 => "grep",
                    _ => "finish",
                };
                KernelEvent::Propose {
                    id,
                    kind: ActionKind::Tool,
                    tool: tool.into(),
                    // Identical arguments 1/3 of the time to exercise loop
                    // detection hard.
                    arguments: if rng.below(3) == 0 {
                        "{\"path\":\"a.txt\"}".into()
                    } else {
                        format!("{{\"path\":\"f{}.txt\"}}", rng.below(8))
                    },
                    idempotent: true,
                    deps: if max_id > 0 && rng.below(4) == 0 {
                        vec![rng.below(max_id)]
                    } else {
                        Vec::new()
                    },
                }
            }
        }
        45..=84 => {
            let id = rng.below(max_id.max(1));
            match rng.below(4) {
                0 => KernelEvent::Outcome {
                    id,
                    ok: false,
                    error: Some(
                        match rng.below(4) {
                            0 => "transient connection reset",
                            1 => "bash: timed out",
                            2 => "error: path escapes workspace root: ../x",
                            _ => "disk quota exceeded",
                        }
                        .to_string(),
                    ),
                    summary: None,
                },
                1 => KernelEvent::Outcome {
                    id,
                    ok: true,
                    error: None,
                    summary: Some("summary".to_string()),
                },
                _ => KernelEvent::Outcome { id, ok: true, error: None, summary: None },
            }
        }
        85..=89 => KernelEvent::Heartbeat { now_ms: 1_000 + rng.below(60_000) },
        90..=92 => KernelEvent::Suspend,
        93..=95 => KernelEvent::Resume,
        96 => KernelEvent::Cancel,
        97 => KernelEvent::ModelDone,
        98 => KernelEvent::RequestStop,
        _ => KernelEvent::Start,
    }
}

fn check_invariants(
    k: &Kernel,
    prev_total: u64,
    prev_terminal: bool,
    prev_status: AgentStatus,
    resp: &KernelResponse,
) -> u64 {
    // I1: budget monotonicity.
    let total = k.budget().total_remaining();
    assert!(total <= prev_total, "budget grew: {total} > {prev_total}");
    // I2: terminal closure — no observable change once terminal.
    if prev_terminal {
        assert!(resp.verdict.is_none(), "verdict after terminal");
        assert!(resp.effects.is_empty(), "effects after terminal");
        assert_eq!(resp.status, prev_status, "status moved after terminal");
    }
    // I3/I4: effects exactly on admission.
    let admitted = matches!(
        resp.verdict,
        Some(Verdict::Approved { .. }) | Some(Verdict::Retry { .. })
    );
    assert_eq!(
        resp.effects.is_empty(),
        !admitted,
        "effects must accompany exactly the admission verdicts: {resp:?}"
    );
    if let Some(v) = &resp.verdict {
        match v {
            Verdict::Denied { .. }
            | Verdict::Deferred { .. }
            | Verdict::RequireApproval { .. }
            | Verdict::RejectedLoop { .. } => {
                assert!(resp.effects.is_empty(), "non-admission verdict with effects")
            }
            Verdict::Approved { .. } | Verdict::Retry { .. } => {
                assert_eq!(resp.effects.len(), 1, "admission emits exactly one effect")
            }
        }
    }
    total
}

fn assert_honesty(k: &Kernel) {
    // I6: Finished only after a finish action completed.
    if k.stop_reason() == StopReason::Finished {
        assert!(k.saw_finish(), "Finished without a completed finish action");
    }
}

#[test]
fn random_traces_preserve_all_invariants() {
    let mut rng = Rng(SEED);
    for trace in 0..25 {
        let mut cfg = PolicyConfig::for_harness(false, 4 + rng.below(8));
        cfg.budget.turns = 4 + rng.below(8);
        cfg.budget.provider_requests = cfg.budget.turns;
        cfg.budget.tool_calls = 8 + rng.below(24);
        cfg.budget.retries = 2 + rng.below(6);
        cfg.budget.wall_ms = 5_000 + rng.below(30_000);
        let mut k = Kernel::new(cfg.clone());
        let mut journal: Vec<KernelEvent> = Vec::new();
        let mut next_id: u64 = 1;
        let mut prev_total = k.budget().total_remaining();
        let mut prev_terminal = false;
        let mut prev_status = k.status();
        for _ in 0..300 {
            let max_id = next_id.saturating_sub(1).max(1);
            let ev = random_event(&mut rng, &mut next_id, max_id);
            journal.push(ev.clone());
            let resp = k.handle(ev);
            prev_total = check_invariants(&k, prev_total, prev_terminal, prev_status, &resp);
            assert_honesty(&k);
            prev_terminal = k.is_terminal();
            prev_status = k.status();
            // I5: replay equivalence at random checkpoints.
            if rng.below(16) == 0 {
                let rebuilt = replay(cfg.clone(), &journal);
                assert_eq!(k, rebuilt, "replay diverged on trace {trace}");
            }
        }
        // A final replay must agree wholesale.
        let rebuilt = replay(cfg, &journal);
        assert_eq!(k, rebuilt, "final replay diverged on trace {trace}");
        assert_honesty(&k);
    }
}
