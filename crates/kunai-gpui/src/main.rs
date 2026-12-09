//! Native GPUI front-end for the Kunai coding harness.
//!
//! The window embeds the same engine as the headless CLI: the agent loop
//! runs on a dedicated thread with its own tokio runtime, streams events
//! over a channel, and the view polls them into the transcript.
//!
//!   kunai-gpui --root . --provider openai --base-url http://localhost:11434/v1 \
//!       --model gemma4:e2b
//!   kunai-gpui --headless --root . --script-demo   # engine without a window

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use gpui::prelude::*;
use gpui::{
    App, Application, Bounds, Context, Entity, EventEmitter, FocusHandle, Focusable, KeyBinding,
    MouseButton, SharedString, Window, WindowBounds, WindowOptions, actions, div, px, rgb, size,
};
use kunai_core::agent::{Agent, Event, RunSummary};
use kunai_core::provider::{AnthropicProvider, OpenAiProvider, Provider, StubProvider, StubTurn};

#[derive(Parser)]
#[command(name = "kunai-gpui", version, about = "Kunai coding harness — native GPUI window")]
struct Args {
    /// Run the engine without opening a window (like `kunai --headless`).
    #[arg(long)]
    headless: bool,
    #[arg(long, default_value = ".")]
    root: PathBuf,
    #[arg(long, value_enum, default_value_t = ProviderKind::Stub)]
    provider: ProviderKind,
    #[arg(long)]
    base_url: Option<String>,
    #[arg(long)]
    model: Option<String>,
    #[arg(long, default_value_t = 16)]
    max_turns: usize,
    #[arg(long)]
    allow_bash: bool,
    #[arg(long)]
    script_demo: bool,
    #[arg(long)]
    prompt: Option<String>,
}

#[derive(Clone, ValueEnum)]
enum ProviderKind {
    Stub,
    Openai,
    Anthropic,
}

fn build_provider(args: &Args) -> Arc<dyn Provider> {
    match args.provider {
        ProviderKind::Stub => Arc::new(StubProvider::new(if args.script_demo {
            demo_script()
        } else {
            Vec::new()
        })),
        ProviderKind::Openai => Arc::new(OpenAiProvider::new(
            args.base_url.clone().unwrap_or_else(|| "https://api.openai.com/v1".into()),
            std::env::var("OPENAI_API_KEY").unwrap_or_default(),
            args.model.clone().unwrap_or_default(),
        )),
        ProviderKind::Anthropic => Arc::new(AnthropicProvider::new(
            args.base_url.clone().unwrap_or_else(|| "https://api.anthropic.com".into()),
            std::env::var("ANTHROPIC_API_KEY").unwrap_or_default(),
            args.model.clone().unwrap_or_default(),
        )),
    }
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
                 r#"{"path":"hello.rs","content":"pub fn greeting() -> &'static str { \"hello from kunai-gpui\" }"}"#.into()),
                ("read_file".into(), r#"{"path":"hello.rs"}"#.into()),
            ],
        },
        StubTurn::Reply {
            text: "Done.".into(),
            tool_calls: vec![("finish".into(), r#"{"summary":"created hello.rs"}"#.into())],
        },
    ]
}

// ------------------------------------------------------------ engine bridge --

enum UiEvent {
    Engine(Event),
    Done(Result<RunSummary, String>),
}

/// Run one agent session on a dedicated thread with its own tokio runtime;
/// events stream back over a std channel the UI polls.
fn spawn_session(args: Args, prompt: String) -> std::sync::mpsc::Receiver<UiEvent> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
        rt.block_on(async move {
            let provider = build_provider(&args);
            let (etx, mut erx) = tokio::sync::mpsc::unbounded_channel::<Event>();
            let forward = tokio::spawn(async move {
                while let Some(ev) = erx.recv().await {
                    if tx.send(UiEvent::Engine(ev)).is_err() {
                        return;
                    }
                }
            });
            let result = (|| async {
                let agent = Agent {
                    max_turns: args.max_turns,
                    allow_bash: args.allow_bash,
                    events: Some(etx),
                    ..Agent::new(provider.as_ref(), &args.root)?
                };
                agent.run(&prompt, None).await.map_err(|e| format!("{e:#}"))
            })()
            .await;
            let _ = forward.await;
            let _ = tx.send(UiEvent::Done(result));
        });
    });
    rx
}

// ------------------------------------------------------------------- input --

actions!(kunai_input, [Submit]);

mod text_input;

use text_input::{SubmitEvent, TextInput};

// --------------------------------------------------------------------- view --

struct KunaiView {
    input: Entity<TextInput>,
    lines: Vec<SharedString>,
    running: bool,
    root: String,
    args: Args,
    events: Option<Arc<Mutex<std::sync::mpsc::Receiver<UiEvent>>>>,
}

impl KunaiView {
    fn push(&mut self, line: impl Into<String>, cx: &mut Context<Self>) {
        self.lines.push(line.into().into());
        if self.lines.len() > 500 {
            let drop = self.lines.len() - 500;
            self.lines.drain(0..drop);
        }
        cx.notify();
    }

    fn submit(&mut self, prompt: String, window: &mut Window, cx: &mut Context<Self>) {
        if self.running || prompt.trim().is_empty() {
            return;
        }
        self.running = true;
        self.push(format!("▶ {prompt}"), cx);
        let mut args = Args {
            provider: match self.args.provider {
                ProviderKind::Stub => ProviderKind::Stub,
                _ => self.args.provider.clone(),
            },
            ..Args::parse_from(std::iter::empty::<String>())
        };
        // Carry the startup configuration rather than re-parsing argv.
        args = Args {
            headless: false,
            root: self.args.root.clone(),
            provider: self.args.provider.clone(),
            base_url: self.args.base_url.clone(),
            model: self.args.model.clone(),
            max_turns: self.args.max_turns,
            allow_bash: self.args.allow_bash,
            script_demo: self.args.script_demo,
            prompt: None,
        };
        let root = args.root.display().to_string();
        let rx = spawn_session(args, prompt);
        self.events = Some(Arc::new(Mutex::new(rx)));
        self.root = root;
        window.focus(&self.input.read(cx).focus_handle(cx));
        cx.notify();

        // Poll engine events into the transcript.
        cx.spawn(|this, mut cx| async move {
            loop {
                cx.background_executor().timer(Duration::from_millis(120)).await;
                let event = {
                    let Some(events) = this
                        .upgrade()
                        .and_then(|v| v.read_with(&cx, |v, _| v.events.clone()))
                    else {
                        return;
                    };
                    let mut guard = events.lock().unwrap();
                    guard.try_recv().ok()
                };
                let Some(event) = event else { continue };
                let done = this
                    .update(&mut cx, |view, cx| {
                        match event {
                            UiEvent::Engine(Event::AssistantText { turn, text }) => {
                                for line in text.lines() {
                                    view.push(format!("[{turn}] {line}"), cx);
                                }
                            }
                            UiEvent::Engine(Event::ToolCall { turn, name, arguments }) => {
                                let args: String = arguments.chars().take(160).collect();
                                view.push(format!("[{turn}] → {name} {args}"), cx);
                            }
                            UiEvent::Engine(Event::ToolResult { turn, name, ok, preview }) => {
                                let mark = if ok { "ok" } else { "ERR" };
                                let preview = preview.lines().next().unwrap_or("");
                                view.push(format!("[{turn}] ← {name} [{mark}] {preview}"), cx);
                            }
                            UiEvent::Done(result) => {
                                view.running = false;
                                match result {
                                    Ok(s) => view.push(
                                        format!(
                                            "— done: turns={} tool_calls={} errors={} finished={}",
                                            s.turns, s.tool_calls, s.tool_errors, s.finished
                                        ),
                                        cx,
                                    ),
                                    Err(e) => view.push(format!("— failed: {e}"), cx),
                                }
                                view.events = None;
                                return true;
                            }
                        }
                        false
                    })
                    .unwrap_or(false);
                if done {
                    return;
                }
            }
        })
        .detach();
    }
}

impl EventEmitter<()> for KunaiView {}

impl Render for KunaiView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let transcript = self
            .lines
            .iter()
            .map(|l| {
                div()
                    .text_sm()
                    .whitespace_normal()
                    .text_color(rgb(0xd4d4d4))
                    .child(l.clone())
            })
            .collect::<Vec<_>>();

        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0x16161e))
            .font_family("Menlo")
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .px_3()
                    .py_2()
                    .border_b_1()
                    .border_color(rgb(0x2a2a36))
                    .child(
                        div()
                            .text_color(rgb(0x9aa0b0))
                            .child(format!("kunai-gpui — {}", self.root)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(if self.running {
                                rgb(0x8fd18f)
                            } else {
                                rgb(0x565c6e)
                            })
                            .child(if self.running { "● running" } else { "○ idle" }),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .flex_col()
                    .gap_1()
                    .p_3()
                    .overflow_y_scroll()
                    .children(transcript),
            )
            .child(
                div()
                    .p_3()
                    .border_t_1()
                    .border_color(rgb(0x2a2a36))
                    .child(self.input.clone()),
            )
            .on_action(cx.listener(|this, _: &Submit, window, cx| {
                let text = this.input.read(cx).content().to_string();
                this.input.update(cx, |input, cx| input.clear(cx));
                this.submit(text, window, cx);
            }))
    }
}

impl Focusable for KunaiView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

// To satisfy Focusable above we need the field; restructure: keep a handle on KunaiView.
impl KunaiView {}

fn run_window(args: Args) -> Result<()> {
    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(900.), px(640.)), cx);
        let window = cx
            .open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    titlebar: Some(gpui::TitlebarOptions {
                        title: Some("kunai".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                |_, cx| {
                    let input = cx.new(|cx| TextInput::new(cx, "Ask kunai to change this workspace…"));
                    let view = cx.new(|cx| KunaiView {
                        input: input.clone(),
                        lines: vec!["kunai ready — type a task and press enter.".into()],
                        running: false,
                        root: String::new(),
                        args: args_clone(&args),
                        events: None,
                        focus_handle: cx.focus_handle(),
                    });
                    cx.subscribe(
                        &input,
                        |this: &mut KunaiView, _emitter, event: &SubmitEvent, cx| {
                            let _ = event;
                            cx.dispatch_action(&this.input.read(cx).focus_handle(cx), Submit);
                        },
                    )
                    .detach();
                    view
                },
            )
            .unwrap();
        window
            .update(cx, |view, window, cx| {
                window.focus(&view.input.read(cx).focus_handle(cx));
                cx.activate(true);
            })
            .ok();
    });
    Ok(())
}

fn args_clone(a: &Args) -> Args {
    Args {
        headless: a.headless,
        root: a.root.clone(),
        provider: a.provider.clone(),
        base_url: a.base_url.clone(),
        model: a.model.clone(),
        max_turns: a.max_turns,
        allow_bash: a.allow_bash,
        script_demo: a.script_demo,
        prompt: a.prompt.clone(),
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    let args = Args::parse();

    if args.headless {
        // Engine without a window: same binary, prospero-style.
        let prompt = match (&args.prompt, args.script_demo) {
            (Some(p), _) => p.clone(),
            (None, true) => "run the scripted demo".into(),
            (None, false) => anyhow::bail!("--headless needs --prompt or --script-demo"),
        };
        let provider = build_provider(&args);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Event>();
        let printer = tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    Event::AssistantText { turn, text } => println!("[turn {turn}] {text}"),
                    Event::ToolCall { turn, name, arguments } => {
                        println!("[turn {turn}] -> {name} {arguments}")
                    }
                    Event::ToolResult { turn, name, ok, preview } => {
                        println!("[turn {turn}] <- {name} [{}] {}", if ok { "ok" } else { "ERR" }, preview.lines().next().unwrap_or(""))
                    }
                }
            }
        });
        let agent = Agent {
            max_turns: args.max_turns,
            allow_bash: args.allow_bash,
            events: Some(tx),
            ..Agent::new(provider.as_ref(), &args.root)?
        };
        let summary = agent.run(&prompt, None).await?;
        drop(agent);
        let _ = printer.await;
        println!(
            "summary: turns={} tool_calls={} errors={} finished={}",
            summary.turns, summary.tool_calls, summary.tool_errors, summary.finished
        );
        return Ok(());
    }

    run_window(args)
}
