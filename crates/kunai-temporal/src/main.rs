//! kunai-workflow: durable Kunai sessions on Temporal, plus a live
//! visualization server that renders real workflow state.
//!
//! Subcommands:
//!   kunai-workflow run     -- start a session workflow and run its worker in-process
//!   kunai-workflow worker  -- run a worker for sessions started elsewhere
//!   kunai-workflow serve   -- HTTP visualization of live workflow state
//!   kunai-workflow status  -- print one session's state once
//!
//! The worker environment pins the endpoint and credentials (see
//! `ProviderConfig` in lib.rs): set KUNAI_PROVIDER / KUNAI_BASE_URL and
//! KUNAI_API_KEY (or the provider-specific variable) before running.

use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde_json::json;
use temporalio_client::{
    Client, ClientOptions, Connection, ConnectionOptions, Url, WorkflowGetResultOptions,
    WorkflowListOptions, WorkflowQueryOptions, WorkflowStartOptions,
};
use temporalio_sdk::{Runtime, Worker, WorkerOptions};

use kunai_core::provider::StubTurn;
use kunai_temporal::{
    KunaiActivities, KunaiSessionWorkflow, ProviderConfig, SessionInput, SessionStateView, TASK_QUEUE,
};

#[derive(Parser)]
#[command(name = "kunai-workflow", version, about = "Durable Kunai sessions as Temporal workflows")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,

    /// Temporal server address.
    #[arg(long, global = true, default_value = "http://localhost:7233")]
    server: String,

    /// Temporal namespace.
    #[arg(long, global = true, default_value = "kunai")]
    namespace: String,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start a session workflow and run a worker for it in this process.
    Run {
        #[command(flatten)]
        session: SessionArgs,
    },
    /// Run a worker; sessions must be started by another process.
    Worker,
    /// Visualize real workflow state at http://localhost:<port>.
    Serve {
        #[arg(long, default_value_t = 8787)]
        port: u16,
    },
    /// Print one session's current state.
    Status {
        #[arg(long)]
        id: String,
    },
}

#[derive(clap::Args, Clone)]
struct SessionArgs {
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value = ".")]
    root: PathBuf,
    #[arg(long, default_value_t = 16)]
    max_turns: usize,
    #[arg(long)]
    allow_bash: bool,
    #[arg(long, default_value = "stub")]
    provider: String,
    /// Must equal the worker-pinned KUNAI_BASE_URL for remote providers.
    #[arg(long, default_value = "")]
    base_url: String,
    #[arg(long, default_value = "")]
    model: String,
    /// Built-in deterministic script for the stub provider.
    #[arg(long)]
    script_demo: bool,
}

fn demo_script() -> Vec<StubTurn> {
    vec![
        StubTurn::Reply {
            text: "Let me look at the workspace first.".into(),
            tool_calls: vec![("list_dir".into(), r#"{"path":"."}"#.into())],
        },
        StubTurn::Reply {
            text: "I'll write a small module and verify it.".into(),
            tool_calls: vec![
                ("write_file".into(),
                 r#"{"path":"hello.rs","content":"pub fn greeting() -> &'static str { \"hello from a durable session\" }"}"#.into()),
                ("read_file".into(), r#"{"path":"hello.rs"}"#.into()),
            ],
        },
        StubTurn::Reply {
            text: "The file is in place. Done.".into(),
            tool_calls: vec![("finish".into(), r#"{"summary":"created hello.rs"}"#.into())],
        },
    ]
}

fn session_input(args: &SessionArgs) -> SessionInput {
    SessionInput {
        prompt: args.prompt.clone(),
        root: std::fs::canonicalize(&args.root).unwrap_or_else(|_| args.root.clone()),
        max_turns: args.max_turns,
        allow_bash: args.allow_bash,
        provider: ProviderConfig {
            kind: args.provider.clone(),
            base_url: args.base_url.clone(),
            model: args.model.clone(),
            stub_script: if args.script_demo { demo_script() } else { Vec::new() },
        },
    }
}

async fn connect(server: &str, namespace: &str) -> Result<Client> {
    let opts = ConnectionOptions::new(Url::from_str(server)?).build();
    let conn = Connection::connect(opts).await.context("connect to temporal server")?;
    Ok(Client::new(conn, ClientOptions::new(namespace).build())?)
}

fn worker_for(runtime: &Runtime, client: Client, allow_bash: bool) -> Result<Worker> {
    let opts = WorkerOptions::new(TASK_QUEUE)
        .register_workflow::<KunaiSessionWorkflow>()?
        .register_activities(KunaiActivities { allow_bash })
        .build();
    Ok(Worker::new(runtime, client, opts)?)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let runtime = Runtime::from_current_tokio(Default::default())?;

    match args.cmd {
        Cmd::Run { session } => {
            let client = connect(&args.server, &args.namespace).await?;
            let input = session_input(&session);
            let mut worker = worker_for(&runtime, client.clone(), session.allow_bash)?;
            let wf_id = format!("kunai-{}", chrono::Utc::now().format("%Y%m%d-%H%M%S"));
            let handle = client
                .start_workflow(
                    KunaiSessionWorkflow::run,
                    input,
                    WorkflowStartOptions::new(TASK_QUEUE, wf_id.clone()).build(),
                )
                .await
                .context("start workflow")?;
            println!("started workflow {wf_id} on task queue {TASK_QUEUE}");

            // The worker's run future is not Send, so it stays on this
            // thread; the workflow result decides when we're done.
            let result = tokio::select! {
                res = handle.get_result(WorkflowGetResultOptions::default()) => res.context("workflow result")?,
                worker_res = worker.run() => {
                    worker_res.context("worker exited before workflow completed")?;
                    unreachable!("worker stopped, but workflow still running");
                }
            };
            println!(
                "finished={} turns={} tool_calls={} tool_errors={}",
                result.finished, result.turns, result.tool_calls, result.tool_errors
            );
            if !result.finish_summary.is_empty() {
                println!("summary: {}", result.finish_summary);
            }
            println!("view: kunai-workflow status --id {wf_id}");
        }
        Cmd::Worker => {
            let client = connect(&args.server, &args.namespace).await?;
            let mut worker = worker_for(&runtime, client, true)?;
            println!("kunai-workflow worker: task queue {TASK_QUEUE}, namespace {}", args.namespace);
            worker.run().await?;
        }
        Cmd::Status { id } => {
            let client = connect(&args.server, &args.namespace).await?;
            let handle = client.get_workflow_handle::<KunaiSessionWorkflow>(id.clone());
            let state = handle
                .query(KunaiSessionWorkflow::state, (), WorkflowQueryOptions::default())
                .await
                .context("query workflow state")?;
            println!("{}", serde_json::to_string_pretty(&json!(state))?);
        }
        Cmd::Serve { port } => {
            serve(args.server, args.namespace, port).await?;
        }
    }
    Ok(())
}

// ------------------------------------------------------------- visualization --

/// HTML-escape a string for safe interpolation into the page.
fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn render_page(sessions: &[(String, String, Option<SessionStateView>)]) -> String {
    let mut body = String::new();
    body.push_str("<h1>Kunai durable sessions</h1><p>Live workflow state, refreshed every 2s.</p>");
    if sessions.is_empty() {
        body.push_str("<p><em>No kunai_session workflows found in this namespace.</em></p>");
    }
    for (id, lifecycle, state) in sessions {
        body.push_str(&format!("<div class='card'><h2>{} <span class='badge'>{}</span></h2>", esc(id), esc(lifecycle)));
        match state {
            Some(s) => {
                let cls = if s.finished { "done" } else { "run" };
                body.push_str(&format!(
                    "<p class='{cls}'>status: {} &middot; turns: {} &middot; provider requests: {} &middot; tool calls: {} ({} errors)</p>",
                    esc(&s.status), s.turns, s.provider_requests, s.tool_calls, s.tool_errors
                ));
                if !s.finish_summary.is_empty() {
                    body.push_str(&format!("<p>finish: {}</p>", esc(&s.finish_summary)));
                }
                body.push_str("<h3>Tool log</h3><table><tr><th>turn</th><th>tool</th><th>ok</th><th>result</th></tr>");
                for e in &s.tool_log {
                    body.push_str(&format!(
                        "<tr><td>{}</td><td>{}</td><td>{}</td><td><code>{}</code></td></tr>",
                        e.turn,
                        esc(&e.name),
                        if e.ok { "ok" } else { "ERR" },
                        esc(&e.result_preview)
                    ));
                }
                body.push_str("</table><h3>Transcript (durable workflow state)</h3><ol class='msgs'>");
                for m in &s.messages {
                    let preview: String = m.content.chars().take(280).collect();
                    body.push_str(&format!(
                        "<li><b>{}</b>: {}</li>",
                        esc(&m.role),
                        esc(&preview)
                    ));
                }
                body.push_str("</ol>");
            }
            None => body.push_str("<p><em>state query unavailable (workflow closed or unreachable)</em></p>"),
        }
        body.push_str("</div>");
    }
    format!(
        "<!doctype html><meta http-equiv='refresh' content='2'><meta charset='utf-8'>\
         <title>kunai sessions</title><style>\
         body{{font-family:ui-monospace,Menlo,monospace;margin:2rem auto;max-width:1100px;background:#111;color:#ddd}}\
         h1{{font-size:1.3rem}} .card{{border:1px solid #444;border-radius:8px;padding:1rem;margin:1rem 0}}\
         .badge{{font-size:.7rem;background:#333;padding:.15rem .5rem;border-radius:1rem}}\
         .run{{color:#8f8}} .done{{color:#88f}} table{{border-collapse:collapse;width:100%}}\
         td,th{{border-bottom:1px solid #333;padding:.25rem .5rem;text-align:left;font-size:.8rem}}\
         code{{color:#8cf}} .msgs li{{font-size:.8rem;margin:.3rem 0}}\
         </style>{body}"
    )
}

async fn collect_state(server: &str, namespace: &str) -> Result<Vec<(String, String, Option<SessionStateView>)>> {
    let client = connect(server, namespace).await?;
    let mut stream = client.list_workflows(
        "WorkflowType='kunai_session'",
        WorkflowListOptions::builder().limit(20).build(),
    );
    use futures::StreamExt;
    let mut out = Vec::new();
    while let Some(Ok(exec)) = stream.next().await {
        let id = exec.id().to_string();
        let lifecycle = format!("{:?}", exec.status());
        let handle = client.get_workflow_handle::<KunaiSessionWorkflow>(id.clone());
        let state = handle
            .query(KunaiSessionWorkflow::state, (), WorkflowQueryOptions::default())
            .await
            .ok();
        out.push((id, lifecycle, state));
    }
    Ok(out)
}

async fn serve(server: String, namespace: String, port: u16) -> Result<()> {
    // Queries are served by a live worker, so the visualization hosts one:
    // without a poller on the task queue, the server refuses state queries
    // for these workflows.
    {
        let server = server.clone();
        let namespace = namespace.clone();
        std::thread::spawn(move || {
            let rt = match tokio::runtime::Runtime::new() {
                Ok(rt) => rt,
                Err(e) => {
                    eprintln!("viz worker: tokio runtime: {e}");
                    return;
                }
            };
            rt.block_on(async move {
                let runtime = match Runtime::from_current_tokio(Default::default()) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("viz worker: runtime: {e}");
                        return;
                    }
                };
                let Ok(client) = connect(&server, &namespace).await else {
                    eprintln!("viz worker: cannot reach {server}");
                    return;
                };
                let Ok(mut worker) = worker_for(&runtime, client, false) else {
                    eprintln!("viz worker: failed to create worker");
                    return;
                };
                eprintln!("viz worker: polling task queue {TASK_QUEUE}");
                let _ = worker.run().await;
            });
        });
    }
    let state = Arc::new((server, namespace.clone()));
    let app = axum::Router::new().route(
        "/",
        axum::routing::get(move || {
            let state = state.clone();
            async move {
                match collect_state(&state.0, &state.1).await {
                    Ok(sessions) => axum::response::Html(render_page(&sessions)),
                    Err(e) => axum::response::Html(format!(
                        "<h1>kunai sessions</h1><p>error contacting Temporal: {e}</p>"
                    )),
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    println!("kunai-workflow visualization: http://127.0.0.1:{port} (namespace {namespace})");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
