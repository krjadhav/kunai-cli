//! Headless Kunai engine: one binary that runs the agent
//! loop in any terminal, over ssh, or in the background — no window needed.
//!
//! Examples:
//!   kunai                                        (interactive REPL, autodetect provider)
//!   kunai "fix the failing test"                 (one-shot with positional prompt)
//!   kunai --allow-bash "run the tests"           (interactive after a first task)
//!   kunai --provider stub --script-demo          (offline deterministic demo)
//!   kunai --provider openai --base-url http://localhost:11434/v1 \
//!         --model gemma4:e2b "add a README"       (local OpenAI-compatible server)

mod interactive;
mod tui;
mod update_check;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use kunai_core::agent::{Agent, Event, SYSTEM_PROMPT};
use kunai_core::provider::{AnthropicProvider, Message, OpenAiProvider, Provider, StubProvider, StubTurn};
use kunai_core::session::Session;
use kunai_policy::{CapGrant, PolicyConfig, ToolCap};

#[derive(Parser)]
#[command(name = "kunai", version, about = "Headless coding harness engine")]
struct Args {
    /// Session root: the workspace the agent may edit.
    #[arg(long, default_value = ".")]
    root: PathBuf,

    /// Provider backend. Default autodetects from env: ANTHROPIC_API_KEY picks
    /// anthropic, else OPENAI_API_KEY picks openai, else stub.
    #[arg(long, value_enum)]
    provider: Option<ProviderKind>,

    /// Base URL for openai/anthropic providers (local or remote endpoint).
    #[arg(long)]
    base_url: Option<String>,

    /// Model name. Defaults: anthropic=claude-sonnet-4-5, openai=gpt-4o-mini.
    #[arg(long)]
    model: Option<String>,

    /// API key (or set KUNAI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY).
    #[arg(long)]
    api_key: Option<String>,

    /// Task for the agent. If omitted, kunai drops into an interactive REPL.
    #[arg(long)]
    prompt: Option<String>,

    /// Positional one-shot prompt (same as --prompt). Omit for REPL.
    #[arg(trailing_var_arg = true)]
    task: Vec<String>,

    /// Maximum provider round-trips.
    #[arg(long, default_value_t = 16)]
    max_turns: usize,

    /// Enable the bash tool (off by default).
    #[arg(long)]
    allow_bash: bool,

    /// Pre-boot capability grant: a tool name that this run is allowed to
    /// call. Pass `--cap-tool` once per tool. When any `--cap-tool` is set
    /// the kernel enforces a capability grant over tool proposals; tools
    /// outside the grant are denied with `CapabilityNotGranted` even if
    /// the permission allow-list would accept them. Unset (default) keeps
    /// legacy behaviour. Pair with `--cap-max-calls NAME=N` to cap how
    /// many times a granted tool can be admitted in the run.
    #[arg(long = "cap-tool", value_name = "TOOL", num_args = 0..)]
    cap_tool: Vec<String>,

    /// Per-tool call quota, `TOOL=N`. Only honoured when the matching tool
    /// also appears in `--cap-tool`.
    #[arg(long = "cap-max-calls", value_name = "TOOL=N", num_args = 0..)]
    cap_max_calls: Vec<String>,

    /// Run a built-in scripted demo with the stub provider (no network).
    #[arg(long)]
    script_demo: bool,

    /// Skip writing the session transcript under <root>/.kunai/sessions.
    #[arg(long)]
    no_session: bool,

    /// Full-screen Temporal-style dashboard with live panes.
    #[arg(long)]
    tui: bool,

    /// Force plain stdin REPL even when attached to a tty.
    #[arg(long)]
    plain: bool,
}

#[derive(Clone, ValueEnum)]
enum ProviderKind {
    Stub,
    Openai,
    Anthropic,
}

impl ProviderKind {
    fn as_str(&self) -> &'static str {
        match self {
            ProviderKind::Stub => "stub",
            ProviderKind::Openai => "openai",
            ProviderKind::Anthropic => "anthropic",
        }
    }
}

fn demo_script() -> Vec<StubTurn> {
    // A deterministic three-turn "session": explore, edit, verify, finish.
    vec![
        StubTurn::Reply {
            text: "Let me look at the workspace first.".into(),
            tool_calls: vec![("list_dir".into(), r#"{"path":"."}"#.into())],
        },
        StubTurn::Reply {
            text: "I'll write a small module and verify it.".into(),
            tool_calls: vec![
                ("write_file".into(),
                 r#"{"path":"hello.rs","content":"pub fn greeting() -> &'static str { \"hello from kunai\" }"}"#.into()),
                ("read_file".into(), r#"{"path":"hello.rs"}"#.into()),
            ],
        },
        StubTurn::Reply {
            text: "The file is in place. Done.".into(),
            tool_calls: vec![("finish".into(), r#"{"summary":"created hello.rs with greeting()"}"#.into())],
        },
    ]
}

fn autodetect_provider() -> ProviderKind {
    if std::env::var_os("ANTHROPIC_API_KEY").is_some() {
        ProviderKind::Anthropic
    } else if std::env::var_os("OPENAI_API_KEY").is_some() {
        ProviderKind::Openai
    } else {
        ProviderKind::Stub
    }
}

fn build_provider(args: &Args, kind: ProviderKind) -> Result<Arc<dyn Provider>> {
    Ok(match kind {
        ProviderKind::Stub => {
            let script = if args.script_demo { demo_script() } else { Vec::new() };
            Arc::new(StubProvider::new(script))
        }
        ProviderKind::Openai => {
            let base_url = args
                .base_url
                .clone()
                .or_else(|| std::env::var("KUNAI_BASE_URL").ok())
                .unwrap_or_else(|| "https://api.openai.com/v1".into());
            let api_key = args
                .api_key
                .clone()
                .or_else(|| std::env::var("KUNAI_API_KEY").ok())
                .or_else(|| std::env::var("OPENAI_API_KEY").ok())
                .unwrap_or_default();
            let model = args
                .model
                .clone()
                .or_else(|| std::env::var("KUNAI_MODEL").ok())
                .unwrap_or_else(|| "gpt-4o-mini".into());
            Arc::new(OpenAiProvider::new(base_url, api_key, model))
        }
        ProviderKind::Anthropic => {
            let base_url = args
                .base_url
                .clone()
                .or_else(|| std::env::var("KUNAI_BASE_URL").ok())
                .unwrap_or_else(|| "https://api.anthropic.com".into());
            let api_key = args
                .api_key
                .clone()
                .or_else(|| std::env::var("KUNAI_API_KEY").ok())
                .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok())
                .unwrap_or_default();
            let model = args
                .model
                .clone()
                .or_else(|| std::env::var("KUNAI_MODEL").ok())
                .unwrap_or_else(|| "claude-sonnet-4-5".into());
            Arc::new(AnthropicProvider::new(base_url, api_key, model))
        }
    })
}

fn spawn_printer() -> (tokio::sync::mpsc::UnboundedSender<Event>, tokio::task::JoinHandle<()>) {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Event>();
    let h = tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            match ev {
                Event::AssistantText { turn, text } => {
                    println!("[turn {turn}] {text}");
                }
                Event::ToolCall { turn, name, arguments } => {
                    println!("[turn {turn}] -> {name} {arguments}");
                }
                Event::ToolResult { turn, name, ok, preview } => {
                    let mark = if ok { "ok" } else { "ERR" };
                    println!(
                        "[turn {turn}] <- {name} [{mark}] {}",
                        preview.lines().next().unwrap_or("")
                    );
                }
            }
        }
    });
    (tx, h)
}

fn read_user_line(prompt: &str) -> Result<Option<String>> {
    print!("{prompt}");
    std::io::stdout().flush().ok();
    let mut buf = String::new();
    let n = std::io::stdin().read_line(&mut buf)?;
    if n == 0 {
        return Ok(None); // EOF
    }
    let line = buf.trim().to_string();
    if line.is_empty() {
        return Ok(Some(String::new()));
    }
    Ok(Some(line))
}

fn default_model_for(kind: &ProviderKind) -> String {
    match kind {
        ProviderKind::Anthropic => "claude-sonnet-4-5".into(),
        ProviderKind::Openai => "gpt-4o-mini".into(),
        ProviderKind::Stub => "stub".into(),
    }
}

fn stdin_is_tty() -> bool {
    use std::io::IsTerminal;
    std::io::stdin().is_terminal()
}

/// Build an optional capability grant from the `--cap-tool` and
/// `--cap-max-calls` flags. Returns `None` when `--cap-tool` is unset so
/// legacy behaviour is preserved.
fn build_cap_grant(cap_tool: &[String], cap_max_calls: &[String]) -> Result<Option<CapGrant>> {
    if cap_tool.is_empty() {
        return Ok(None);
    }
    let mut g = CapGrant::empty();
    for name in cap_tool {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        // Honour a matching quota if one was passed; otherwise no quota.
        let mut max: Option<u32> = None;
        for raw in cap_max_calls {
            let (k, v) = raw
                .split_once('=')
                .with_context(|| format!("expected TOOL=N, got {raw}"))?;
            if k.trim() == name {
                max = Some(
                    v.trim()
                        .parse::<u32>()
                        .with_context(|| format!("invalid quota for {k}: {v}"))?,
                );
            }
        }
        g.push(match max {
            Some(n) => ToolCap::with_max_calls(name, n),
            None => ToolCap::new(name),
        });
    }
    Ok(Some(g))
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args = Args::parse();
    if update_check::require_current().await? {
        return Ok(());
    }

    let kind = args.provider.clone().unwrap_or_else(autodetect_provider);
    let provider = build_provider(&args, kind.clone())?;

    let positional = if args.task.is_empty() {
        None
    } else {
        Some(args.task.join(" "))
    };
    let one_shot_prompt = args.prompt.clone().or(positional);

    // TUI path keeps the old one-shot behaviour (needs a prompt).
    if args.tui {
        let prompt = one_shot_prompt
            .clone()
            .context("--tui requires a prompt (positional or --prompt)")?;
        let session = if args.no_session {
            None
        } else {
            Some(Session::create(
                &args.root,
                provider.name(),
                provider.model(),
                &prompt,
            )?)
        };
        return tui::run(
            args.root.clone(),
            prompt,
            args.max_turns,
            args.allow_bash,
            provider,
            session,
        )
        .await;
    }

    // Default experience on a tty with no prompt: launch the interactive TUI.
    if one_shot_prompt.is_none() && !args.plain && stdin_is_tty() {
        let model = args
            .model
            .clone()
            .or_else(|| std::env::var("KUNAI_MODEL").ok())
            .unwrap_or_else(|| default_model_for(&kind));
        let cfg = interactive::PaneCfg {
            root: args.root.clone(),
            provider_kind: kind.as_str().to_string(),
            model,
            base_url: args.base_url.clone(),
            api_key: args.api_key.clone(),
            allow_bash: args.allow_bash,
            max_turns: args.max_turns,
        };
        return interactive::run(cfg).await;
    }

    let caps = build_cap_grant(&args.cap_tool, &args.cap_max_calls)?;
    let mut policy = PolicyConfig::for_harness(args.allow_bash, args.max_turns as u64);
    policy.caps = caps.clone();
    let caps_summary = match &policy.caps {
        None => "off".to_string(),
        Some(g) => format!(
            "[{}]",
            g.tools
                .iter()
                .map(|c| match c.max_calls {
                    Some(n) => format!("{}={}", c.tool, n),
                    None => c.tool.clone(),
                })
                .collect::<Vec<_>>()
                .join(",")
        ),
    };

    let (tx, printer) = spawn_printer();
    let agent = Agent {
        max_turns: args.max_turns,
        allow_bash: args.allow_bash,
        events: Some(tx),
        policy_config: Some(policy),
        ..Agent::new(provider.as_ref(), &args.root).context("agent")?
    };

    println!(
        "kunai {} · root={} provider={}/{} max_turns={} allow_bash={} caps={}",
        env!("CARGO_PKG_VERSION"),
        std::fs::canonicalize(&args.root)?.display(),
        provider.name(),
        provider.model(),
        args.max_turns,
        args.allow_bash,
        caps_summary
    );

    match one_shot_prompt {
        Some(prompt) => {
            let session = if args.no_session {
                None
            } else {
                Some(Session::create(
                    &args.root,
                    provider.name(),
                    provider.model(),
                    &prompt,
                )?)
            };
            let summary = agent.run(&prompt, session.as_ref()).await?;
            drop(agent);
            let _ = printer.await;
            println!(
                "summary: turns={} tool_calls={} tool_errors={} finished={} ({})",
                summary.turns, summary.tool_calls, summary.tool_errors, summary.finished,
                summary.stop_reason
            );
            if !summary.finish_summary.is_empty() {
                println!("finish: {}", summary.finish_summary);
            }
            if let Some(s) = &session {
                println!("session: {}", s.dir().display());
            }
        }
        None => {
            if matches!(kind, ProviderKind::Stub) && !args.script_demo {
                eprintln!(
                    "note: no ANTHROPIC_API_KEY / OPENAI_API_KEY in env — using the stub \
                     provider. Set one, pass --provider, or use --script-demo."
                );
            }
            println!(
                "interactive mode. type a task and press enter. \
                 blank line or ctrl-d exits. /exit, /quit also work."
            );

            let mut messages = vec![Message::system(SYSTEM_PROMPT)];
            let mut session: Option<Session> = None;
            let mut turn_cursor = 0usize;

            loop {
                let input = match read_user_line("\nyou> ") {
                    Ok(Some(s)) => s,
                    Ok(None) => {
                        println!();
                        break;
                    }
                    Err(e) => {
                        eprintln!("input error: {e}");
                        break;
                    }
                };
                let line = input.trim();
                if line.is_empty() {
                    break;
                }
                if matches!(line, "/exit" | "/quit") {
                    break;
                }

                if session.is_none() && !args.no_session {
                    session = Some(Session::create(
                        &args.root,
                        provider.name(),
                        provider.model(),
                        line,
                    )?);
                }

                let summary = match agent
                    .run_continuation(&mut messages, line, session.as_ref(), turn_cursor)
                    .await
                {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("error: {e:#}");
                        continue;
                    }
                };
                turn_cursor += summary.turns;
                println!(
                    "— turns={} tool_calls={} tool_errors={} finished={} ({})",
                    summary.turns, summary.tool_calls, summary.tool_errors, summary.finished,
                    summary.stop_reason
                );
                if !summary.finish_summary.is_empty() {
                    println!("finish: {}", summary.finish_summary);
                }
            }
            drop(agent);
            let _ = printer.await;
            if let Some(s) = &session {
                println!("session: {}", s.dir().display());
            }
        }
    }

    Ok(())
}
