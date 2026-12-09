use kunai_core::agent::{Agent, Event};
use kunai_core::provider::{StubProvider, StubTurn};

#[tokio::test]
async fn agent_edits_workspace_and_finishes() {
    let tmp = tempfile::tempdir().unwrap();
    let provider = StubProvider::new(vec![
        StubTurn::Reply {
            text: "I'll take a look".into(),
            tool_calls: vec![
                ("write_file".into(), r#"{"path":"src/lib.rs","content":"pub fn answer() -> i32 { 42 }"}"#.into()),
                ("read_file".into(), r#"{"path":"src/lib.rs"}"#.into()),
            ],
        },
        StubTurn::Reply {
            text: "Verified".into(),
            tool_calls: vec![("finish".into(), r#"{"summary":"created src/lib.rs"}"#.into())],
        },
    ]);
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let agent = Agent {
        events: Some(tx),
        ..Agent::new(&provider, tmp.path()).unwrap()
    };
    let summary = agent.run("create a lib", None).await.unwrap();
    assert!(summary.finished, "agent should finish");
    assert_eq!(summary.tool_calls, 3);
    assert_eq!(summary.tool_errors, 0);
    let written = std::fs::read_to_string(tmp.path().join("src/lib.rs")).unwrap();
    assert!(written.contains("42"));

    // All events delivered.
    let mut saw_call = false;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, Event::ToolCall { ref name, .. } if name == "write_file") {
            saw_call = true;
        }
    }
    assert!(saw_call);
}

#[tokio::test]
async fn agent_recovers_from_bad_tool_calls() {
    let tmp = tempfile::tempdir().unwrap();
    let provider = StubProvider::new(vec![
        StubTurn::Reply {
            text: "oops".into(),
            tool_calls: vec![
                ("no_such_tool".into(), "{}".into()),
                ("edit_file".into(), r#"{"path":"a.txt","old":"zzz","new":"y"}"#.into()),
            ],
        },
        StubTurn::Reply {
            text: "recovered".into(),
            tool_calls: vec![("finish".into(), r#"{"summary":"done"}"#.into())],
        },
    ]);
    std::fs::write(tmp.path().join("a.txt"), "hello").unwrap();
    let agent = Agent::new(&provider, tmp.path()).unwrap();
    let summary = agent.run("try stuff", None).await.unwrap();
    assert!(summary.finished);
    assert_eq!(summary.tool_errors, 2);
}

#[tokio::test]
async fn workspace_confines_writes() {
    let tmp = tempfile::tempdir().unwrap();
    // Tool dispatch is confined; the agent cannot write outside the root.
    let stub = StubProvider::new(vec![StubTurn::Reply {
        text: "escape attempt".into(),
        tool_calls: vec![("write_file".into(), r#"{"path":"../../outside.txt","content":"x"}"#.into())],
    }]);
    let agent = Agent::new(&stub, tmp.path()).unwrap();
    let summary = agent.run("escape", None).await.unwrap();
    assert_eq!(summary.tool_errors, 1);
    assert!(!tmp.path().parent().unwrap().join("outside.txt").exists());
}
