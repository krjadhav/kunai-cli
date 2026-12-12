//! Interactive TUI: prompt box + transcript, slash commands, split panes.
//!
//! Default experience when `kunai` runs on a tty without a prompt. Designed
//! to stay cheap for swarm use: single-threaded tokio runtime, redraw only
//! on events, bounded transcript, agent runs as a spawned task so the UI
//! never stalls.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use crossterm::event::{Event as TermEvent, EventStream, KeyCode, KeyEvent, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use futures::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Terminal;
use tokio::sync::mpsc;

use kunai_core::agent::{Agent, Event as AgentEvent, RunSummary, SYSTEM_PROMPT};
use kunai_core::provider::{
    AnthropicProvider, Message, OpenAiProvider, Provider, StubProvider,
};
use kunai_core::session::Session;

const MAX_LINES: usize = 2000;

const SPLASH_ART: &str = r"                 _.---.
   .-.          /     `--._
  ( O )=///////=|==========>
   `-'          \     _.--'
                 `---'";

#[derive(Clone, Debug)]
pub struct PaneCfg {
    pub root: PathBuf,
    pub provider_kind: String,
    pub model: String,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub allow_bash: bool,
    pub max_turns: usize,
}

enum UiEvent {
    AgentEv { pane: usize, ev: AgentEvent },
    Done { pane: usize, messages: Vec<Message>, result: anyhow::Result<RunSummary> },
}

struct Pane {
    cfg: PaneCfg,
    provider: Arc<dyn Provider>,
    messages: Vec<Message>,
    transcript: Vec<String>,
    input: String,
    cursor: usize,
    scroll: u16,
    running: bool,
    session: Option<Arc<Session>>,
    turn_cursor: usize,
}

impl Pane {
    fn new(cfg: PaneCfg) -> Result<Self> {
        let provider = build_provider(&cfg)?;
        Ok(Self {
            cfg,
            provider,
            messages: vec![Message::system(SYSTEM_PROMPT)],
            transcript: Vec::new(),
            input: String::new(),
            cursor: 0,
            scroll: 0,
            running: false,
            session: None,
            turn_cursor: 0,
        })
    }

    fn push(&mut self, line: impl Into<String>) {
        self.transcript.push(line.into());
        if self.transcript.len() > MAX_LINES {
            let drop = self.transcript.len() - MAX_LINES;
            self.transcript.drain(0..drop);
        }
    }

    fn header(&self) -> String {
        let mode = if self.running { "running" } else { "idle" };
        format!(
            "{}/{} · {} · bash={} · {}",
            self.provider.name(),
            self.provider.model(),
            self.cfg.root.display(),
            if self.cfg.allow_bash { "on" } else { "off" },
            mode
        )
    }
}

fn build_provider(cfg: &PaneCfg) -> Result<Arc<dyn Provider>> {
    Ok(match cfg.provider_kind.as_str() {
        "stub" => Arc::new(StubProvider::new(Vec::new())),
        "openai" => {
            let base = cfg
                .base_url
                .clone()
                .or_else(|| std::env::var("KUNAI_BASE_URL").ok())
                .unwrap_or_else(|| "https://api.openai.com/v1".into());
            let key = cfg
                .api_key
                .clone()
                .or_else(|| std::env::var("KUNAI_API_KEY").ok())
                .or_else(|| std::env::var("OPENAI_API_KEY").ok())
                .unwrap_or_default();
            Arc::new(OpenAiProvider::new(base, key, cfg.model.clone()))
        }
        "anthropic" => {
            let base = cfg
                .base_url
                .clone()
                .or_else(|| std::env::var("KUNAI_BASE_URL").ok())
                .unwrap_or_else(|| "https://api.anthropic.com".into());
            let key = cfg
                .api_key
                .clone()
                .or_else(|| std::env::var("KUNAI_API_KEY").ok())
                .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok())
                .unwrap_or_default();
            Arc::new(AnthropicProvider::new(base, key, cfg.model.clone()))
        }
        other => anyhow::bail!("unknown provider: {other}"),
    })
}

struct App {
    panes: Vec<Pane>,
    focus: usize,
    status: String,
    quit: bool,
    ui_tx: mpsc::UnboundedSender<UiEvent>,
}

impl App {
    fn new(initial: PaneCfg, ui_tx: mpsc::UnboundedSender<UiEvent>) -> Result<Self> {
        let pane = Pane::new(initial)?;
        Ok(Self {
            panes: vec![pane],
            focus: 0,
            status: "ready. type /help for commands.".into(),
            quit: false,
            ui_tx,
        })
    }

    fn focused(&mut self) -> &mut Pane {
        &mut self.panes[self.focus]
    }

    fn submit(&mut self) {
        let pane_idx = self.focus;
        let input = self.panes[pane_idx].input.trim().to_string();
        if input.is_empty() {
            return;
        }
        self.panes[pane_idx].input.clear();
        self.panes[pane_idx].cursor = 0;

        if let Some(cmd) = input.strip_prefix('/') {
            self.run_command(pane_idx, cmd.trim());
            return;
        }

        if self.panes[pane_idx].running {
            self.status = "pane busy; wait for current task to finish".into();
            return;
        }

        self.dispatch_agent(pane_idx, input);
    }

    fn dispatch_agent(&mut self, pane_idx: usize, user_input: String) {
        let pane = &mut self.panes[pane_idx];
        pane.push(format!("you> {user_input}"));

        if pane.session.is_none() {
            match Session::create(
                &pane.cfg.root,
                pane.provider.name(),
                pane.provider.model(),
                &user_input,
            ) {
                Ok(s) => pane.session = Some(Arc::new(s)),
                Err(e) => pane.push(format!("! session create failed: {e:#}")),
            }
        }

        let (raw_tx, mut raw_rx) = mpsc::unbounded_channel::<AgentEvent>();
        let ui_tx = self.ui_tx.clone();
        // Forward agent events into the shared UI channel, tagged with pane id.
        tokio::spawn(async move {
            while let Some(ev) = raw_rx.recv().await {
                if ui_tx.send(UiEvent::AgentEv { pane: pane_idx, ev }).is_err() {
                    break;
                }
            }
        });

        let provider = Arc::clone(&pane.provider);
        let root = pane.cfg.root.clone();
        let allow_bash = pane.cfg.allow_bash;
        let max_turns = pane.cfg.max_turns;
        let session = pane.session.clone();
        let turn_cursor = pane.turn_cursor;
        let mut messages = std::mem::take(&mut pane.messages);
        let ui_tx = self.ui_tx.clone();
        pane.running = true;

        tokio::spawn(async move {
            let agent_res = Agent::new(provider.as_ref(), &root).map(|base| Agent {
                max_turns,
                allow_bash,
                events: Some(raw_tx),
                ..base
            });
            let result = match agent_res {
                Ok(agent) => {
                    agent
                        .run_continuation(
                            &mut messages,
                            &user_input,
                            session.as_deref(),
                            turn_cursor,
                        )
                        .await
                }
                Err(e) => Err(e),
            };
            let _ = ui_tx.send(UiEvent::Done { pane: pane_idx, messages, result });
        });
    }

    fn run_command(&mut self, pane_idx: usize, cmd: &str) {
        let mut parts = cmd.split_whitespace();
        let head = parts.next().unwrap_or("");
        let args: Vec<&str> = parts.collect();
        match head {
            "help" | "?" => {
                let p = &mut self.panes[pane_idx];
                p.push("commands:");
                p.push("  /provider <stub|openai|anthropic>  switch backend on this pane");
                p.push("  /model <name>                       set model");
                p.push("  /base-url <url>                     set endpoint base url");
                p.push("  /key <value>                        set api key (session only)");
                p.push("  /allow-bash <on|off>                toggle bash tool");
                p.push("  /root <path>                        change workspace root");
                p.push("  /max-turns <n>                      agent round-trip budget");
                p.push("  /status                             show pane header");
                p.push("  /clear                              clear transcript");
                p.push("  /reset                              clear conversation state");
                p.push("  /split                              split into two panes");
                p.push("  /close                              close focused pane");
                p.push("  /quit                               exit kunai");
                p.push("keys: Enter submit · Tab switch pane · Ctrl-B split · Ctrl-W close");
                p.push("      Ctrl-C quit · Ctrl-L clear · PgUp/PgDn scroll");
            }
            "quit" | "exit" | "q" => self.quit = true,
            "provider" => {
                if let Some(v) = args.first() {
                    self.panes[pane_idx].cfg.provider_kind = (*v).to_string();
                    match build_provider(&self.panes[pane_idx].cfg) {
                        Ok(p) => {
                            self.panes[pane_idx].provider = p;
                            self.panes[pane_idx].push(format!("provider set: {v}"));
                        }
                        Err(e) => self.panes[pane_idx].push(format!("! {e:#}")),
                    }
                } else {
                    self.panes[pane_idx].push("usage: /provider <stub|openai|anthropic>");
                }
            }
            "model" => {
                if let Some(v) = args.first() {
                    self.panes[pane_idx].cfg.model = (*v).to_string();
                    match build_provider(&self.panes[pane_idx].cfg) {
                        Ok(p) => {
                            self.panes[pane_idx].provider = p;
                            self.panes[pane_idx].push(format!("model set: {v}"));
                        }
                        Err(e) => self.panes[pane_idx].push(format!("! {e:#}")),
                    }
                } else {
                    self.panes[pane_idx].push("usage: /model <name>");
                }
            }
            "base-url" => {
                if let Some(v) = args.first() {
                    self.panes[pane_idx].cfg.base_url = Some((*v).to_string());
                    if let Ok(p) = build_provider(&self.panes[pane_idx].cfg) {
                        self.panes[pane_idx].provider = p;
                    }
                    self.panes[pane_idx].push(format!("base-url set: {v}"));
                } else {
                    self.panes[pane_idx].push("usage: /base-url <url>");
                }
            }
            "key" => {
                if let Some(v) = args.first() {
                    self.panes[pane_idx].cfg.api_key = Some((*v).to_string());
                    if let Ok(p) = build_provider(&self.panes[pane_idx].cfg) {
                        self.panes[pane_idx].provider = p;
                    }
                    self.panes[pane_idx].push("api key set (not persisted)");
                } else {
                    self.panes[pane_idx].push("usage: /key <value>");
                }
            }
            "allow-bash" => {
                let on = matches!(args.first().copied(), Some("on" | "true" | "1" | "yes"));
                self.panes[pane_idx].cfg.allow_bash = on;
                self.panes[pane_idx].push(format!("allow-bash: {on}"));
            }
            "root" => {
                if let Some(v) = args.first() {
                    self.panes[pane_idx].cfg.root = PathBuf::from(v);
                    self.panes[pane_idx].push(format!("root set: {v}"));
                } else {
                    self.panes[pane_idx].push("usage: /root <path>");
                }
            }
            "max-turns" => {
                if let Some(v) = args.first().and_then(|s| s.parse().ok()) {
                    self.panes[pane_idx].cfg.max_turns = v;
                    self.panes[pane_idx].push(format!("max-turns: {v}"));
                } else {
                    self.panes[pane_idx].push("usage: /max-turns <n>");
                }
            }
            "status" => {
                let h = self.panes[pane_idx].header();
                self.panes[pane_idx].push(format!("status: {h}"));
            }
            "clear" => {
                self.panes[pane_idx].transcript.clear();
                self.panes[pane_idx].scroll = 0;
            }
            "reset" => {
                self.panes[pane_idx].messages = vec![Message::system(SYSTEM_PROMPT)];
                self.panes[pane_idx].turn_cursor = 0;
                self.panes[pane_idx].session = None;
                self.panes[pane_idx].push("conversation reset");
            }
            "split" => {
                if self.panes.len() >= 2 {
                    self.status = "already have two panes. /close one first.".into();
                } else {
                    match Pane::new(self.panes[pane_idx].cfg.clone()) {
                        Ok(p) => {
                            self.panes.push(p);
                            self.focus = self.panes.len() - 1;
                            self.status = "split. Tab switches panes.".into();
                        }
                        Err(e) => self.status = format!("split failed: {e:#}"),
                    }
                }
            }
            "close" => {
                if self.panes.len() > 1 {
                    self.panes.remove(pane_idx);
                    if self.focus >= self.panes.len() {
                        self.focus = self.panes.len() - 1;
                    }
                } else {
                    self.quit = true;
                }
            }
            other => {
                self.panes[pane_idx].push(format!("unknown command: /{other} (try /help)"));
            }
        }
    }
}

fn apply_key(app: &mut App, k: KeyEvent) {
    let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
    match k.code {
        KeyCode::Char('c') if ctrl => app.quit = true,
        KeyCode::Char('b') if ctrl => app.run_command(app.focus, "split"),
        KeyCode::Char('w') if ctrl => {
            let f = app.focus;
            app.run_command(f, "close");
        }
        KeyCode::Char('l') if ctrl => {
            let f = app.focus;
            app.run_command(f, "clear");
        }
        KeyCode::Tab => {
            if !app.panes.is_empty() {
                app.focus = (app.focus + 1) % app.panes.len();
            }
        }
        KeyCode::PageUp => {
            app.focused().scroll = app.focused().scroll.saturating_add(5);
        }
        KeyCode::PageDown => {
            app.focused().scroll = app.focused().scroll.saturating_sub(5);
        }
        KeyCode::Enter => app.submit(),
        KeyCode::Backspace => {
            let p = app.focused();
            if p.cursor > 0 {
                p.cursor = p.input[..p.cursor].char_indices().next_back().unwrap().0;
                p.input.remove(p.cursor);
            }
        }
        KeyCode::Left => {
            let p = app.focused();
            if p.cursor > 0 {
                p.cursor = p.input[..p.cursor].char_indices().next_back().unwrap().0;
            }
        }
        KeyCode::Right => {
            let p = app.focused();
            if p.cursor < p.input.len() {
                p.cursor += p.input[p.cursor..].chars().next().unwrap().len_utf8();
            }
        }
        KeyCode::Home => app.focused().cursor = 0,
        KeyCode::End => {
            let p = app.focused();
            p.cursor = p.input.len();
        }
        KeyCode::Char(c) => {
            let p = app.focused();
            p.input.insert(p.cursor, c);
            p.cursor += c.len_utf8();
        }
        _ => {}
    }
}

fn handle_agent_ev(app: &mut App, pane: usize, ev: AgentEvent) {
    if pane >= app.panes.len() {
        return;
    }
    let p = &mut app.panes[pane];
    match ev {
        AgentEvent::AssistantText { turn, text } => p.push(format!("[t{turn}] {text}")),
        AgentEvent::ToolCall { turn, name, arguments } => {
            let trimmed: String = arguments.chars().take(160).collect();
            p.push(format!("[t{turn}] -> {name} {trimmed}"));
        }
        AgentEvent::ToolResult { turn, name, ok, preview } => {
            let mark = if ok { "ok" } else { "ERR" };
            let one = preview.lines().next().unwrap_or("").to_string();
            p.push(format!("[t{turn}] <- {name} [{mark}] {one}"));
        }
    }
}

fn draw(app: &App, f: &mut ratatui::Frame) {
    let area = f.area();
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(1), Constraint::Length(1)])
        .split(area);

    let panes_area = outer[0];
    let pane_rects = if app.panes.len() == 2 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(panes_area)
    } else {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(100)])
            .split(panes_area)
    };

    for (i, pane) in app.panes.iter().enumerate() {
        let is_focus = i == app.focus;
        draw_pane(f, pane_rects[i], pane, is_focus);
    }

    let status_style = Style::default().fg(Color::Black).bg(Color::Cyan);
    let hint = format!(
        " kunai · pane {}/{} · {} ",
        app.focus + 1,
        app.panes.len(),
        app.status
    );
    let status = Paragraph::new(hint).style(status_style);
    f.render_widget(status, outer[1]);
}

fn draw_pane(f: &mut ratatui::Frame, area: Rect, pane: &Pane, is_focus: bool) {
    let inner = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(1), Constraint::Length(3)])
        .split(area);

    let border_style = if is_focus {
        Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(Color::DarkGray)
    };

    // Transcript.
    let t_block = Block::default()
        .borders(Borders::ALL)
        .border_style(border_style)
        .title(Span::styled(
            format!(" {} ", pane.header()),
            Style::default().fg(Color::White),
        ));
    let version = concat!(" v", env!("CARGO_PKG_VERSION"), " ");
    let t_block = t_block.title(Line::from(version).right_aligned());
    let visible_h = inner[0].height.saturating_sub(2) as usize;
    let total = pane.transcript.len();
    let scroll = pane.scroll as usize;
    let end = total.saturating_sub(scroll);
    let start = end.saturating_sub(visible_h.max(1));
    let lines: Vec<Line> = pane.transcript[start..end]
        .iter()
        .map(|s| {
            let style = if s.starts_with("you>") {
                Style::default().fg(Color::Yellow)
            } else if s.starts_with("! ") {
                Style::default().fg(Color::Red)
            } else if s.starts_with("[t") && s.contains("ERR") {
                Style::default().fg(Color::Red)
            } else if s.starts_with("[t") && s.contains(" <- ") {
                Style::default().fg(Color::Green)
            } else if s.starts_with("[t") && s.contains(" -> ") {
                Style::default().fg(Color::Magenta)
            } else {
                Style::default()
            };
            Line::from(Span::styled(s.clone(), style))
        })
        .collect();
    let body = t_block.inner(inner[0]);
    f.render_widget(t_block, inner[0]);
    if pane.transcript.is_empty() {
        let accent = Style::default().fg(Color::Cyan);
        let mut welcome = Vec::new();
        if body.height >= 15 && body.width >= 30 {
            welcome.extend(SPLASH_ART.lines().map(|row| Line::styled(row, accent)));
        }
        welcome.push(Line::styled("K U N A I", accent.add_modifier(Modifier::BOLD)));
        welcome.push(Line::from("/help for commands · Enter to submit"));
        if pane.cfg.provider_kind == "stub" {
            welcome.push(Line::styled("Demo provider active", Style::default().fg(Color::Yellow)));
            welcome.push(Line::from("Set OPENAI_API_KEY or ANTHROPIC_API_KEY and restart."));
        }
        welcome.push(Line::from(""));
        welcome.push(Line::from("Try a task with your model"));
        welcome.push(Line::styled("Explain how this repo starts up", accent));
        welcome.push(Line::styled("Find TODOs and group them by file", accent));
        let offset = body.height.saturating_sub(welcome.len() as u16 + 2) / 2;
        let region = Rect::new(body.x, body.y + offset, body.width, body.height - offset);
        f.render_widget(Paragraph::new(welcome).centered().wrap(Wrap { trim: false }), region);
    } else {
        f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), body);
    }

    // Input.
    let prompt = if pane.running { "… " } else { "> " };
    let input_line = format!("{prompt}{}", pane.input);
    let input = Paragraph::new(input_line).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(border_style),
    );
    f.render_widget(input, inner[1]);

    if is_focus {
        let x = inner[1].x
            + 1
            + prompt.len() as u16
            + pane.input[..pane.cursor].chars().count() as u16;
        f.set_cursor_position((x.min(inner[1].x + inner[1].width.saturating_sub(2)), inner[1].y + 1));
    }
}

pub async fn run(initial: PaneCfg) -> Result<()> {
    enable_raw_mode().context("enable raw mode")?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen).context("enter alt screen")?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend).context("terminal")?;

    let res = run_loop(&mut terminal, initial).await;

    disable_raw_mode().ok();
    execute!(terminal.backend_mut(), LeaveAlternateScreen).ok();
    terminal.show_cursor().ok();
    res
}

async fn run_loop<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    initial: PaneCfg,
) -> Result<()> {
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<UiEvent>();
    let mut app = App::new(initial, ui_tx)?;
    let mut term_events = EventStream::new();

    terminal.draw(|f| draw(&app, f))?;

    loop {
        tokio::select! {
            biased;
            maybe_ev = term_events.next() => match maybe_ev {
                Some(Ok(TermEvent::Key(k))) => apply_key(&mut app, k),
                Some(Ok(TermEvent::Resize(_, _))) => {}
                Some(Err(e)) => { app.status = format!("input error: {e}"); }
                _ => {}
            },
            maybe_ui = ui_rx.recv() => match maybe_ui {
                Some(UiEvent::AgentEv { pane, ev }) => handle_agent_ev(&mut app, pane, ev),
                Some(UiEvent::Done { pane, messages, result }) => {
                    if pane < app.panes.len() {
                        let p = &mut app.panes[pane];
                        p.messages = messages;
                        p.running = false;
                        match result {
                            Ok(sum) => {
                                p.turn_cursor += sum.turns;
                                p.push(format!(
                                    "— turns={} tool_calls={} errors={} finished={}",
                                    sum.turns, sum.tool_calls, sum.tool_errors, sum.finished
                                ));
                                if !sum.finish_summary.is_empty() {
                                    p.push(format!("finish: {}", sum.finish_summary));
                                }
                            }
                            Err(e) => p.push(format!("! agent error: {e:#}")),
                        }
                    }
                }
                None => break,
            },
        }

        if app.quit || app.panes.is_empty() {
            break;
        }
        terminal.draw(|f| draw(&app, f))?;
    }
    Ok(())
}
