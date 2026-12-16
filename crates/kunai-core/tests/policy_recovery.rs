//! Fault-injection tests for the policy runtime: crash recovery via journal
//! replay, re-execution planning of idempotent in-flight work, and the
//! no-rerun guarantee for non-idempotent tools.

use kunai_core::agent::Agent;
use kunai_core::provider::{StubProvider, StubTurn};
use kunai_policy::{replay, KernelEvent, PolicyConfig};

fn propose(id: u64, tool: &str, args: &str) -> KernelEvent {
    KernelEvent::Propose {
        id,
        kind: kunai_policy::ActionKind::Tool,
        tool: tool.to_string(),
        arguments: args.to_string(),
        idempotent: tool != "bash",
        deps: Vec::new(),
    }
}

#[test]
fn runtime_recovers_from_crash_by_replay() {
    let tmp = tempfile::tempdir().unwrap();
    let journal = tmp.path().join("policy_journal.jsonl");

    // Phase 1: a run starts, proposes work, and "crashes" mid-flight (the
    // runtime is dropped without any Outcome for action 2).
    {
        let mut rt = kunai_core::policy::PolicyRuntime::create(
            PolicyConfig::for_harness(false, 8),
            Some(journal.clone()),
        )
        .unwrap();
        assert!(!rt.recovered());
        rt.handle(propose(1, "write_file", r#"{"path":"a.txt","content":"hello"}"#)).unwrap();
        rt.handle(KernelEvent::Outcome { id: 1, ok: true, error: None, summary: None }).unwrap();
        rt.handle(propose(2, "edit_file", r#"{"path":"a.txt","old":"hello","new":"world"}"#)).unwrap();
        // no outcome for 2: "crash"
    }

    // Phase 2: a fresh runtime replays the journal and reconciles.
    let mut rt = kunai_core::policy::PolicyRuntime::create(
        PolicyConfig::for_harness(false, 8),
        Some(journal.clone()),
    )
    .unwrap();
    assert!(rt.recovered(), "journal must be detected");
    // The idempotent edit (still Running at the crash) is re-planned exactly
    // once; the write is not re-run.
    let effects = rt.reconcile();
    assert_eq!(effects.len(), 1);
    assert_eq!(effects[0].id, 2);
    assert_eq!(effects[0].tool, "edit_file");
}

#[test]
fn non_idempotent_action_is_never_rerun_after_crash() {
    let tmp = tempfile::tempdir().unwrap();
    let journal = tmp.path().join("policy_journal.jsonl");
    let mut events: Vec<KernelEvent> = vec![KernelEvent::Start];
    {
        let mut k = kunai_policy::Kernel::new(PolicyConfig::for_harness(true, 8));
        k.handle(KernelEvent::Start);
        let mut ev = propose(1, "bash", r#"{"command":"echo ran >> count.txt"}"#);
        events.push(ev.clone());
        k.handle(ev);
        // crash before outcome
    }
    let mut k = replay(PolicyConfig::for_harness(true, 8), &events);
    let effects = k.reconcile();
    assert!(effects.is_empty(), "bash must never be re-planned");
    let rec = k.scheduler().actions().iter().find(|a| a.id == 1).unwrap();
    assert_eq!(
        rec.status,
        kunai_policy::ActionStatus::UnknownOutcome,
        "crashed bash action is marked UnknownOutcome, not re-executed"
    );
}

#[tokio::test]
async fn agent_run_ends_with_honest_stop_reason() {
    let tmp = tempfile::tempdir().unwrap();
    let provider = StubProvider::new(vec![StubTurn::Reply {
        text: "done".into(),
        tool_calls: vec![("finish".into(), r#"{"summary":"ok"}"#.into())],
    }]);
    let agent = Agent::new(&provider, tmp.path()).unwrap();
    let summary = agent.run("finish now", None).await.unwrap();
    assert!(summary.finished);
    assert_eq!(summary.stop_reason, "finished");
    assert_eq!(summary.finish_summary, "ok");
}

#[tokio::test]
async fn agent_turn_budget_stops_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    // A provider that never finishes: every turn proposes one read.
    let script: Vec<StubTurn> = (0..8)
        .map(|_| StubTurn::Reply {
            text: "again".into(),
            tool_calls: vec![("read_file".into(), r#"{"path":"a.txt"}"#.into())],
        })
        .collect();
    let provider = StubProvider::new(script);
    std::fs::write(tmp.path().join("a.txt"), "x").unwrap();
    let agent = Agent { max_turns: 3, ..Agent::new(&provider, tmp.path()).unwrap() };
    let summary = agent.run("loop", None).await.unwrap();
    assert_eq!(summary.turns, 3);
    assert!(!summary.finished);
    assert_eq!(summary.stop_reason, "budget exhausted");
}

#[tokio::test]
async fn run_with_session_writes_replayable_journal() {
    let tmp = tempfile::tempdir().unwrap();
    let session = kunai_core::session::Session::create(tmp.path(), "stub", "stub", "p").unwrap();
    let provider = StubProvider::new(vec![StubTurn::Reply {
        text: "done".into(),
        tool_calls: vec![("finish".into(), r#"{"summary":"journaled"}"#.into())],
    }]);
    let agent = Agent::new(&provider, tmp.path()).unwrap();
    let summary = agent.run("go", Some(&session)).await.unwrap();
    assert!(summary.finished);

    let journal = session.dir().join("policy_journal.jsonl");
    assert!(journal.exists());
    let text = std::fs::read_to_string(&journal).unwrap();
    assert!(!text.trim().is_empty());
    // The journal replays to a terminal kernel with an honest reason.
    let events: Vec<KernelEvent> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let k = replay(PolicyConfig::for_harness(false, 8), &events);
    assert!(k.is_terminal());
    assert_eq!(k.stop_reason(), kunai_policy::StopReason::Finished);
    assert_eq!(k.finish_summary(), "journaled");
}


#[tokio::test]
async fn dbg_budget() {
    let tmp = tempfile::tempdir().unwrap();
    let script: Vec<StubTurn> = (0..8)
        .map(|_| StubTurn::Reply {
            text: "again".into(),
            tool_calls: vec![("read_file".into(), r#"{"path":"a.txt"}"#.into())],
        })
        .collect();
    let provider = StubProvider::new(script);
    std::fs::write(tmp.path().join("a.txt"), "x").unwrap();
    let agent = Agent { max_turns: 3, ..Agent::new(&provider, tmp.path()).unwrap() };
    let summary = agent.run("loop", None).await.unwrap();
    eprintln!("DBG {summary:?}");
}
