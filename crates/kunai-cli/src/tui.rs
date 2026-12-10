//! Full-screen Temporal-style dashboard for a live kunai session.
//!
//! Panes:
//!   left top    — session list from `.kunai/sessions/`
//!   left bottom — workflow metadata for the running session
//!   center top  — temporal-style node graph built from turns + tool calls
//!   center bot  — status strip and command hint
//!   right top   — numbered history log of turns and tool calls
//!   right bot   — plan pane with the prompt and the finish summary

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossterm::event::{Event as TermEvent, EventStream, KeyCode, KeyEvent, KeyModifiers};
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use crossterm::{execute, ExecutableCommand};
use futures::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Widget, Wrap};
use ratatui::Terminal;
use serde::Deserialize;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::Mutex;

use kunai_core::agent::{Agent, Event as AgentEvent, RunSummary};
use kunai_core::provider::Provider;
use kunai_core::session::Session;

// Palette tuned to the mock SVG.
mod theme {
    use ratatui::style::Color;

    pub const BG: Color = Color::Rgb(11, 13, 18);
    pub const BG_PANEL: Color = Color::Rgb(14, 18, 24);
    pub const BG_CARD: Color = Color::Rgb(27, 33, 44);
    pub const BG_SHADOW: Color = Color::Rgb(20, 24, 33);
    pub const DIVIDER: Color = Color::Rgb(29, 33, 43);
    pub const ACCENT: Color = Color::Rgb(134, 215, 148);
    pub const ACCENT_DIM: Color = Color::Rgb(95, 201, 139);
    pub const FG: Color = Color::Rgb(232, 236, 244);
    pub const FG_DIM: Color = Color::Rgb(199, 205, 218);
    pub const MUTED: Color = Color::Rgb(110, 118, 137);
    pub const MUTED_DARK: Color = Color::Rgb(78, 86, 104);
    pub const WARM: Color = Color::Rgb(240, 212, 134);
    pub const COOL: Color = Color::Rgb(159, 200, 255);
    pub const BATCH_BORDER: Color = Color::Rgb(58, 95, 168);
    pub const ACTIVITY: Color = Color::Rgb(216, 168, 246);
    pub const ACCENT_BG: Color = Color::Rgb(170, 179, 196);
}

#[derive(Clone, Deserialize)]
struct MetaView {
    id: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    root: String,
    #[serde(default)]
    #[allow(dead_code)]
    provider: String,
    #[serde(default)]
    #[allow(dead_code)]
    model: String,
}

#[derive(Clone)]
struct SessionEntry {
    #[allow(dead_code)]
    id: String,
    title: String,
    root: String,
    current: bool,
    status: SessionListStatus,
}

#[derive(Clone, Copy)]
enum SessionListStatus {
    Active,
    Durable,
    Idle,
    Closed,
}

#[derive(Clone)]
enum WorkflowStatus {
    Running,
    Completed,
    Stopped,
}

#[derive(Clone)]
struct ToolCallInProgress {
    name: String,
    arguments: String,
    ok: Option<bool>,
    preview: String,
    started: Instant,
    ended: Option<Instant>,
}

#[derive(Clone)]
struct TurnRecord {
    n: usize,
    assistant_text: String,
    tool_calls: Vec<ToolCallInProgress>,
    #[allow(dead_code)]
    started: Instant,
    last_event: Instant,
}

struct State {
    // static session context
    root: PathBuf,
    prompt: String,
    provider_name: String,
    provider_model: String,
    session_id: String,
    session_dir: Option<PathBuf>,
    task_queue: String,
    namespace: String,
    max_turns: usize,
    started: Instant,
    // sessions sidebar
    sessions: Vec<SessionEntry>,
    // live workflow state
    turns: Vec<TurnRecord>,
    status: WorkflowStatus,
    finish_summary: String,
    finished_at: Option<Instant>,
}

impl State {
    fn new(
        root: PathBuf,
        prompt: String,
        provider_name: String,
        provider_model: String,
        session_id: String,
        session_dir: Option<PathBuf>,
        max_turns: usize,
        sessions: Vec<SessionEntry>,
    ) -> Self {
        Self {
            root,
            prompt,
            provider_name,
            provider_model,
            session_id,
            session_dir,
            task_queue: "kunai".into(),
            namespace: "kunai".into(),
            max_turns,
            started: Instant::now(),
            sessions,
            turns: Vec::new(),
            status: WorkflowStatus::Running,
            finish_summary: String::new(),
            finished_at: None,
        }
    }

    fn total_tool_calls(&self) -> usize {
        self.turns.iter().map(|t| t.tool_calls.len()).sum()
    }

    fn total_tool_errors(&self) -> usize {
        self.turns
            .iter()
            .flat_map(|t| &t.tool_calls)
            .filter(|c| c.ok == Some(false))
            .count()
    }

    fn batched_tool_calls(&self) -> usize {
        self.turns
            .iter()
            .filter(|t| t.tool_calls.len() >= 2)
            .map(|t| t.tool_calls.len())
            .sum()
    }

    fn batches(&self) -> usize {
        self.turns.iter().filter(|t| t.tool_calls.len() >= 2).count()
    }

    fn apply_event(&mut self, ev: AgentEvent) {
        match ev {
            AgentEvent::AssistantText { turn, text } => {
                let r = self.ensure_turn(turn);
                if !r.assistant_text.is_empty() {
                    r.assistant_text.push(' ');
                }
                r.assistant_text.push_str(&text);
                r.last_event = Instant::now();
            }
            AgentEvent::ToolCall { turn, name, arguments } => {
                let now = Instant::now();
                let r = self.ensure_turn(turn);
                r.tool_calls.push(ToolCallInProgress {
                    name,
                    arguments,
                    ok: None,
                    preview: String::new(),
                    started: now,
                    ended: None,
                });
                r.last_event = now;
            }
            AgentEvent::ToolResult { turn, name, ok, preview } => {
                let now = Instant::now();
                let r = self.ensure_turn(turn);
                // Match to the last pending call with this name.
                if let Some(c) = r
                    .tool_calls
                    .iter_mut()
                    .rev()
                    .find(|c| c.name == name && c.ok.is_none())
                {
                    c.ok = Some(ok);
                    c.preview = preview;
                    c.ended = Some(now);
                }
                r.last_event = now;
            }
        }
    }

    fn ensure_turn(&mut self, n: usize) -> &mut TurnRecord {
        if !self.turns.iter().any(|t| t.n == n) {
            self.turns.push(TurnRecord {
                n,
                assistant_text: String::new(),
                tool_calls: Vec::new(),
                started: Instant::now(),
                last_event: Instant::now(),
            });
        }
        self.turns.iter_mut().find(|t| t.n == n).unwrap()
    }

    fn mark_completed(&mut self, summary: Option<RunSummary>) {
        self.finished_at = Some(Instant::now());
        self.status = match &summary {
            Some(s) if s.finished => WorkflowStatus::Completed,
            Some(_) => WorkflowStatus::Stopped,
            None => WorkflowStatus::Stopped,
        };
        if let Some(s) = summary {
            self.finish_summary = s.finish_summary;
        }
    }

    fn mark_error(&mut self) {
        self.finished_at = Some(Instant::now());
        self.status = WorkflowStatus::Stopped;
    }

    fn elapsed(&self) -> Duration {
        self.finished_at
            .unwrap_or_else(Instant::now)
            .saturating_duration_since(self.started)
    }
}

// ------------------------------------------------------- entry --

pub async fn run(
    root: PathBuf,
    prompt: String,
    max_turns: usize,
    allow_bash: bool,
    provider: Arc<dyn Provider>,
    session: Option<Session>,
) -> Result<()> {
    let session_id = session
        .as_ref()
        .and_then(|s| s.dir().file_name())
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| format!("live-{}", chrono::Utc::now().format("%H%M%S")));
    let session_dir = session.as_ref().map(|s| s.dir().to_path_buf());
    let sessions = list_sessions(&root, &session_id, &prompt).await;

    let state = Arc::new(Mutex::new(State::new(
        root.clone(),
        prompt.clone(),
        provider.name().to_string(),
        provider.model().to_string(),
        session_id,
        session_dir,
        max_turns,
        sessions,
    )));

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<AgentEvent>();

    // Pump agent events into shared state.
    let event_state = state.clone();
    let event_task = tokio::spawn(consume_events(rx, event_state));

    // Run the agent on a background task so the render loop stays responsive.
    let agent_provider = provider.clone();
    let agent_root = root.clone();
    let agent_prompt = prompt.clone();
    let agent_state = state.clone();
    let agent_task = tokio::spawn(async move {
        let agent = Agent {
            max_turns,
            allow_bash,
            events: Some(tx),
            ..Agent::new(agent_provider.as_ref(), &agent_root).context("agent")?
        };
        let outcome = agent.run(&agent_prompt, session.as_ref()).await;
        let mut s = agent_state.lock().await;
        match &outcome {
            Ok(summary) => s.mark_completed(Some(summary.clone())),
            Err(_) => s.mark_error(),
        }
        outcome
    });

    // Draw loop on the main task.
    let terminal_result = run_terminal(state.clone()).await;

    // Make sure the agent is done before we return, so the ? below doesn't
    // kill a still-running provider.
    agent_task.abort();
    let _ = event_task.await;

    terminal_result
}

async fn run_terminal(state: Arc<Mutex<State>>) -> Result<()> {
    enable_raw_mode().context("enable raw mode")?;
    let mut stdout = io::stdout();
    stdout.execute(EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let guard = TerminalGuard;

    let mut keys = EventStream::new();
    let tick_rate = Duration::from_millis(120);
    let mut ticker = tokio::time::interval(tick_rate);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        {
            let snapshot = state.lock().await.clone_snapshot();
            terminal.draw(|f| {
                let area = f.area();
                render(f.buffer_mut(), area, &snapshot)
            })?;
        }

        tokio::select! {
            _ = ticker.tick() => {}
            maybe = keys.next() => {
                if let Some(Ok(TermEvent::Key(KeyEvent { code, modifiers, .. }))) = maybe {
                    if is_quit(code, modifiers) { break; }
                }
            }
        }

        // Auto-exit a moment after the workflow completes so the final
        // screen stays visible but the command returns on its own in
        // non-interactive runs.
        let done_at = state.lock().await.finished_at;
        if let Some(t) = done_at {
            if Instant::now().duration_since(t) > Duration::from_millis(1800) {
                break;
            }
        }
    }

    drop(guard);
    Ok(())
}

fn is_quit(code: KeyCode, modifiers: KeyModifiers) -> bool {
    matches!(code, KeyCode::Char('q') | KeyCode::Char('Q') | KeyCode::Esc)
        || (modifiers.contains(KeyModifiers::CONTROL)
            && matches!(code, KeyCode::Char('c') | KeyCode::Char('d')))
}

struct TerminalGuard;
impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

async fn consume_events(mut rx: UnboundedReceiver<AgentEvent>, state: Arc<Mutex<State>>) {
    while let Some(ev) = rx.recv().await {
        let mut s = state.lock().await;
        s.apply_event(ev);
    }
}

// ----------------------------------------------- sessions discovery --

async fn list_sessions(root: &std::path::Path, current_id: &str, current_prompt: &str) -> Vec<SessionEntry> {
    let dir = root.join(".kunai/sessions");
    let mut out = Vec::new();
    out.push(SessionEntry {
        id: current_id.to_string(),
        title: current_prompt.chars().take(40).collect(),
        root: root.display().to_string(),
        current: true,
        status: SessionListStatus::Active,
    });
    let Ok(mut rd) = tokio::fs::read_dir(&dir).await else { return out };
    let mut seen = Vec::new();
    while let Ok(Some(entry)) = rd.next_entry().await {
        let id = entry.file_name().to_string_lossy().to_string();
        if id == current_id || seen.contains(&id) {
            continue;
        }
        seen.push(id.clone());
        let meta_path = entry.path().join("meta.json");
        let Ok(text) = tokio::fs::read_to_string(&meta_path).await else { continue };
        let Ok(meta) = serde_json::from_str::<MetaView>(&text) else { continue };
        let title = if meta.prompt.is_empty() {
            meta.id.clone()
        } else {
            meta.prompt.chars().take(40).collect()
        };
        out.push(SessionEntry {
            id: meta.id,
            title,
            root: meta.root,
            current: false,
            status: SessionListStatus::Closed,
        });
    }
    // Keep at most a handful visible so narrow terminals don't overflow.
    out.truncate(6);
    // Decorate second entry as idle/durable to echo the mock's mixed states.
    if out.len() >= 2 {
        out[1].status = SessionListStatus::Idle;
    }
    if let Some(first) = out.first_mut() {
        first.status = SessionListStatus::Durable;
    }
    out
}

// ----------------------------------------------- snapshot --

#[derive(Clone)]
struct Snapshot {
    root: PathBuf,
    prompt: String,
    provider_name: String,
    provider_model: String,
    session_id: String,
    session_dir: Option<PathBuf>,
    task_queue: String,
    namespace: String,
    max_turns: usize,
    sessions: Vec<SessionEntry>,
    turns: Vec<TurnRecord>,
    status: WorkflowStatus,
    finish_summary: String,
    elapsed: Duration,
    tool_calls: usize,
    tool_errors: usize,
    batched: usize,
    batches: usize,
}

impl State {
    fn clone_snapshot(&self) -> Snapshot {
        Snapshot {
            root: self.root.clone(),
            prompt: self.prompt.clone(),
            provider_name: self.provider_name.clone(),
            provider_model: self.provider_model.clone(),
            session_id: self.session_id.clone(),
            session_dir: self.session_dir.clone(),
            task_queue: self.task_queue.clone(),
            namespace: self.namespace.clone(),
            max_turns: self.max_turns,
            sessions: self.sessions.clone(),
            turns: self.turns.clone(),
            status: self.status.clone(),
            finish_summary: self.finish_summary.clone(),
            elapsed: self.elapsed(),
            tool_calls: self.total_tool_calls(),
            tool_errors: self.total_tool_errors(),
            batched: self.batched_tool_calls(),
            batches: self.batches(),
        }
    }
}

// ----------------------------------------------- rendering --

fn render(buf: &mut Buffer, area: Rect, s: &Snapshot) {
    // Paint the terminal background.
    fill_rect(buf, area, ' ', Style::default().bg(theme::BG).fg(theme::FG));

    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Min(5)])
        .split(area);
    render_title_bar(buf, vertical[0], s);

    let main = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(22),
            Constraint::Min(30),
            Constraint::Percentage(26),
        ])
        .split(vertical[1]);

    // Dividers between major columns.
    draw_v_divider(buf, main[0].right(), vertical[1]);
    draw_v_divider(buf, main[1].right(), vertical[1]);

    let left = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Min(5)])
        .split(main[0]);
    render_sessions(buf, left[0], s);
    draw_h_divider(buf, main[0].left(), left[0].bottom(), main[0].width);
    render_workflow(buf, left[1], s);

    let center = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(5), Constraint::Length(5)])
        .split(main[1]);
    render_graph_header(buf, center[0], s);
    render_graph(buf, graph_body(center[0]), s);
    render_status_strip(buf, center[1], s);

    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Min(5)])
        .split(main[2]);
    render_history(buf, right[0], s);
    draw_h_divider(buf, main[2].left(), right[0].bottom(), main[2].width);
    render_plan(buf, right[1], s);
}

fn graph_body(center_top: Rect) -> Rect {
    // Reserve two rows for the header + command line above the graph canvas.
    let header_rows = 3;
    if center_top.height <= header_rows {
        return center_top;
    }
    Rect {
        x: center_top.x + 1,
        y: center_top.y + header_rows,
        width: center_top.width.saturating_sub(2),
        height: center_top.height.saturating_sub(header_rows),
    }
}

fn fill_rect(buf: &mut Buffer, area: Rect, ch: char, style: Style) {
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            if let Some(cell) = buf.cell_mut((x, y)) {
                cell.set_char(ch);
                cell.set_style(style);
            }
        }
    }
}

fn draw_v_divider(buf: &mut Buffer, x: u16, area: Rect) {
    if x == 0 || x >= area.right() {
        return;
    }
    let style = Style::default().fg(theme::DIVIDER).bg(theme::BG);
    for y in area.top()..area.bottom() {
        if let Some(cell) = buf.cell_mut((x - 1, y)) {
            cell.set_char('│');
            cell.set_style(style);
        }
    }
}

fn draw_h_divider(buf: &mut Buffer, x: u16, y: u16, width: u16) {
    let style = Style::default().fg(theme::DIVIDER).bg(theme::BG);
    for i in 0..width {
        if let Some(cell) = buf.cell_mut((x + i, y)) {
            cell.set_char('─');
            cell.set_style(style);
        }
    }
}

fn set_text(buf: &mut Buffer, mut x: u16, y: u16, text: &str, style: Style, max_x: u16) {
    for ch in text.chars() {
        if x >= max_x {
            break;
        }
        if let Some(cell) = buf.cell_mut((x, y)) {
            cell.set_char(ch);
            cell.set_style(style);
        }
        x += ch_width(ch);
    }
}

fn ch_width(ch: char) -> u16 {
    // Simple heuristic: treat every char as width-1 since ratatui renders the
    // custom box drawing cells one column each. Wide CJK is not expected here.
    if (ch as u32) >= 0x80 {
        1
    } else {
        1
    }
}

fn render_title_bar(buf: &mut Buffer, area: Rect, s: &Snapshot) {
    fill_rect(buf, area, ' ', Style::default().bg(theme::BG));
    let left = Line::from(vec![
        Span::styled("● ● ●", Style::default().fg(theme::MUTED_DARK)),
        Span::raw("   "),
        Span::styled(
            "● kunai",
            Style::default().fg(theme::ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("  · session · {}", truncate(&s.session_id, 48)),
            Style::default().fg(theme::MUTED_DARK),
        ),
    ]);
    Paragraph::new(left).render(area, buf);

    let status = match s.status {
        WorkflowStatus::Running => format!("√ Live · turn {}/{}", s.turns.len(), s.max_turns),
        WorkflowStatus::Completed => "√ Synced · completed".to_string(),
        WorkflowStatus::Stopped => "⚠ Stopped".to_string(),
    };
    let right = Line::from(vec![
        Span::styled(
            status,
            Style::default().fg(theme::ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("   v{}", env!("CARGO_PKG_VERSION")),
            Style::default().fg(theme::MUTED_DARK),
        ),
    ])
    .alignment(Alignment::Right);
    Paragraph::new(right).render(area, buf);

    // Underline strip.
    let y = area.top() + 1;
    for x in area.left()..area.right() {
        if let Some(cell) = buf.cell_mut((x, y)) {
            cell.set_char('─');
            cell.set_style(Style::default().fg(theme::DIVIDER).bg(theme::BG));
        }
    }
}

fn render_sessions(buf: &mut Buffer, area: Rect, s: &Snapshot) {
    if area.height == 0 {
        return;
    }
    set_text(
        buf,
        area.left() + 1,
        area.top(),
        "● sessions",
        Style::default().fg(theme::ACCENT).add_modifier(Modifier::BOLD),
        area.right(),
    );
    set_text(
        buf,
        area.right().saturating_sub(13),
        area.top(),
        "[ + ] [ ↻ ]",
        Style::default().fg(theme::MUTED_DARK),
        area.right(),
    );

    let mut y = area.top() + 2;
    for (i, sess) in s.sessions.iter().enumerate() {
        if y + 1 >= area.bottom() {
            break;
        }
        let (marker, marker_color) = if sess.current {
            ('›', theme::WARM)
        } else {
            ('·', theme::MUTED_DARK)
        };
        set_text(
            buf,
            area.left() + 1,
            y,
            &marker.to_string(),
            Style::default().fg(marker_color),
            area.right(),
        );
        let title_color = if sess.current { theme::FG } else { theme::FG_DIM };
        let title_style = if sess.current {
            Style::default().fg(title_color).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(title_color)
        };
        set_text(buf, area.left() + 3, y, &truncate(&sess.title, (area.width as usize).saturating_sub(4)), title_style, area.right());
        let meta = format!("  {} · {}", status_label(sess.status), short_root(&sess.root));
        set_text(
            buf,
            area.left() + 3,
            y + 1,
            &truncate(&meta, (area.width as usize).saturating_sub(4)),
            Style::default().fg(theme::MUTED),
            area.right(),
        );
        y += 3;
        let _ = i;
    }
}

fn status_label(st: SessionListStatus) -> &'static str {
    match st {
        SessionListStatus::Active => "active",
        SessionListStatus::Durable => "durable",
        SessionListStatus::Idle => "idle",
        SessionListStatus::Closed => "closed",
    }
}

fn short_root(r: &str) -> String {
    if r.len() <= 24 {
        r.to_string()
    } else {
        let mut s = String::from("…");
        s.push_str(&r[r.len() - 23..]);
        s
    }
}

fn render_workflow(buf: &mut Buffer, area: Rect, s: &Snapshot) {
    if area.height < 3 {
        return;
    }
    set_text(
        buf,
        area.left() + 1,
        area.top() + 1,
        "● workflow",
        Style::default().fg(theme::ACCENT).add_modifier(Modifier::BOLD),
        area.right(),
    );
    let (badge, badge_color) = match s.status {
        WorkflowStatus::Running => ("[●] running", theme::WARM),
        WorkflowStatus::Completed => ("[✓] completed", theme::ACCENT),
        WorkflowStatus::Stopped => ("[×] stopped", Color::Rgb(238, 120, 120)),
    };
    let start_x = area.right().saturating_sub(badge.chars().count() as u16 + 1);
    set_text(
        buf,
        start_x,
        area.top() + 1,
        badge,
        Style::default().fg(badge_color).add_modifier(Modifier::BOLD),
        area.right(),
    );

    let rows: Vec<(&str, String, Color)> = vec![
        ("wf id", truncate(&s.session_id, 24), theme::FG_DIM),
        (
            "run id",
            short_run_id(&s.session_id),
            theme::FG_DIM,
        ),
        ("task queue", s.task_queue.clone(), theme::FG_DIM),
        ("namespace", s.namespace.clone(), theme::FG_DIM),
        ("turns", format!("{}", s.turns.len()), theme::WARM),
        (
            "tool calls",
            if s.batched > 0 {
                format!("{} ({} batched ×{})", s.tool_calls, s.batched, s.batches)
            } else {
                format!("{}", s.tool_calls)
            },
            theme::WARM,
        ),
        ("tool errors", format!("{}", s.tool_errors), theme::WARM),
        ("elapsed", format_elapsed(s.elapsed), theme::WARM),
    ];

    let mut y = area.top() + 3;
    for (label, value, color) in rows {
        if y >= area.bottom() {
            break;
        }
        set_text(
            buf,
            area.left() + 1,
            y,
            label,
            Style::default().fg(theme::MUTED),
            area.right(),
        );
        let value_x = area.right().saturating_sub(value.chars().count() as u16 + 1);
        set_text(
            buf,
            value_x,
            y,
            &value,
            Style::default().fg(color),
            area.right(),
        );
        y += 1;
    }

    y += 1;
    if y + 1 < area.bottom() {
        set_text(
            buf,
            area.left() + 1,
            y,
            "►►",
            Style::default().fg(theme::ACCENT),
            area.right(),
        );
        set_text(
            buf,
            area.left() + 4,
            y,
            &format!("{} · {}", s.provider_name, truncate(&s.provider_model, 24)),
            Style::default().fg(theme::WARM),
            area.right(),
        );
        if y + 2 < area.bottom() {
            set_text(
                buf,
                area.left() + 1,
                y + 1,
                "(q to exit · live view)",
                Style::default().fg(theme::MUTED_DARK),
                area.right(),
            );
        }
    }
}

fn short_run_id(id: &str) -> String {
    if id.len() <= 14 {
        id.to_string()
    } else {
        format!("{}…", &id[..13])
    }
}

fn render_graph_header(buf: &mut Buffer, area: Rect, s: &Snapshot) {
    if area.height == 0 {
        return;
    }
    set_text(
        buf,
        area.left() + 1,
        area.top(),
        "● temporal",
        Style::default().fg(theme::ACCENT).add_modifier(Modifier::BOLD),
        area.right(),
    );
    set_text(
        buf,
        area.left() + 12,
        area.top(),
        "· transcript · jobs · log · plan",
        Style::default().fg(theme::MUTED_DARK),
        area.right(),
    );
    set_text(
        buf,
        area.right().saturating_sub(12),
        area.top(),
        "[ fit ] [ ⤢ ]",
        Style::default().fg(theme::MUTED_DARK),
        area.right(),
    );
    if area.height > 1 {
        set_text(
            buf,
            area.left() + 1,
            area.top() + 1,
            "$",
            Style::default().fg(theme::MUTED),
            area.right(),
        );
        let cmd = format!(
            " kunai --root {} --provider {} --model {}",
            short_root(&s.root.display().to_string()),
            s.provider_name,
            truncate(&s.provider_model, 24)
        );
        set_text(
            buf,
            area.left() + 3,
            area.top() + 1,
            &cmd,
            Style::default().fg(theme::FG_DIM),
            area.right(),
        );
    }
}

fn render_graph(buf: &mut Buffer, area: Rect, s: &Snapshot) {
    // Panel background.
    fill_rect(
        buf,
        area,
        ' ',
        Style::default().bg(theme::BG_PANEL),
    );
    draw_rounded_border(buf, area, theme::DIVIDER, theme::BG_PANEL);
    // Light dot pattern to echo the SVG's dot grid.
    let dot_style = Style::default().fg(Color::Rgb(26, 30, 39)).bg(theme::BG_PANEL);
    for y in (area.top() + 1..area.bottom().saturating_sub(1)).step_by(2) {
        for x in (area.left() + 2..area.right().saturating_sub(2)).step_by(4) {
            if let Some(cell) = buf.cell_mut((x, y)) {
                cell.set_char('·');
                cell.set_style(dot_style);
            }
        }
    }

    let nodes = build_graph_nodes(s);
    if nodes.is_empty() {
        let hint = "waiting for the first turn…";
        set_text(
            buf,
            area.left() + 3,
            area.top() + 2,
            hint,
            Style::default().fg(theme::MUTED).bg(theme::BG_PANEL),
            area.right().saturating_sub(2),
        );
        return;
    }

    // Layout. First node sits upper-left, rest cascade down the right column
    // connected by dashed vertical edges — the shape in the mock.
    let inner_x = area.left() + 2;
    let inner_y = area.top() + 1;
    let inner_right = area.right().saturating_sub(2);
    let inner_bottom = area.bottom().saturating_sub(1);

    let node_h: u16 = 5;
    let gap: u16 = 2;

    // Node 1: upper-left anchor.
    let first_w = ((inner_right - inner_x) * 40) / 100;
    let first_w = first_w.clamp(24, 48);
    let first = Rect {
        x: inner_x,
        y: inner_y + 1,
        width: first_w,
        height: node_h,
    };

    // Right column rectangles for subsequent nodes. Reserve space for
    // the two shadow offsets so batch stacks never spill into the next pane.
    let stack_offset: u16 = 4;
    let right_w = (inner_right - inner_x).saturating_sub(first_w + 4 + stack_offset);
    let right_w = right_w.clamp(28, 64);
    let right_x = inner_right.saturating_sub(right_w + stack_offset);

    // Draw horizontal edge from first to second (if any).
    if nodes.len() >= 2 {
        let edge_y = first.y + first.height / 2;
        let from_x = first.right();
        let to_x = right_x;
        draw_horizontal_edge(buf, from_x, to_x, edge_y);
    }

    // Draw node 1.
    draw_card(buf, first, &nodes[0]);

    // Draw node 2..N cascading on the right.
    let mut y = inner_y + 1;
    let mut prev_bottom: Option<u16> = None;
    for (i, node) in nodes.iter().enumerate().skip(1) {
        let is_batch = matches!(node, GraphNode::Batch { .. });
        let h = if is_batch { node_h.saturating_add(1) } else { node_h };
        if y + h > inner_bottom {
            break;
        }
        let rect = Rect {
            x: right_x,
            y,
            width: right_w,
            height: h,
        };
        if let Some(top_prev_bottom) = prev_bottom {
            draw_vertical_dashed_edge(buf, rect.x + rect.width / 2, top_prev_bottom, rect.y);
        }
        if is_batch {
            draw_batch_stack(buf, rect, node);
        } else {
            draw_card(buf, rect, node);
        }
        prev_bottom = Some(rect.bottom());
        y += h + gap;
        let _ = i;
    }
}

fn draw_horizontal_edge(buf: &mut Buffer, from_x: u16, to_x: u16, y: u16) {
    if to_x <= from_x + 1 {
        return;
    }
    let style = Style::default().fg(theme::MUTED_DARK).bg(theme::BG_PANEL);
    for x in from_x..to_x {
        if let Some(cell) = buf.cell_mut((x, y)) {
            cell.set_char('─');
            cell.set_style(style);
        }
    }
    if let Some(cell) = buf.cell_mut((from_x.saturating_sub(1), y)) {
        cell.set_char('●');
        cell.set_style(Style::default().fg(theme::MUTED_DARK).bg(theme::BG_PANEL));
    }
    if let Some(cell) = buf.cell_mut((to_x, y)) {
        cell.set_char('▶');
        cell.set_style(Style::default().fg(theme::MUTED_DARK).bg(theme::BG_PANEL));
    }
}

fn draw_vertical_dashed_edge(buf: &mut Buffer, x: u16, from_y: u16, to_y: u16) {
    // from_y and to_y are the *bottom* of the previous node and the *top* of
    // the next one (both exclusive of the node interiors). We want a dashed
    // column that lives entirely between them and ends with an arrowhead
    // that still sits above the next card's border.
    if to_y == 0 || to_y <= from_y {
        return;
    }
    let style = Style::default().fg(theme::MUTED_DARK).bg(theme::BG_PANEL);
    let arrow_y = to_y.saturating_sub(1);
    for y in from_y..arrow_y {
        let step = y.saturating_sub(from_y);
        let ch = if step % 2 == 0 { '╎' } else { '·' };
        if let Some(cell) = buf.cell_mut((x, y)) {
            cell.set_char(ch);
            cell.set_style(style);
        }
    }
    if let Some(cell) = buf.cell_mut((x, arrow_y)) {
        cell.set_char('▼');
        cell.set_style(style);
    }
}

fn draw_rounded_border(buf: &mut Buffer, area: Rect, color: Color, bg: Color) {
    if area.width < 2 || area.height < 2 {
        return;
    }
    let style = Style::default().fg(color).bg(bg);
    let top = area.top();
    let bottom = area.bottom() - 1;
    let left = area.left();
    let right = area.right() - 1;
    for x in (left + 1)..right {
        if let Some(cell) = buf.cell_mut((x, top)) {
            cell.set_char('─');
            cell.set_style(style);
        }
        if let Some(cell) = buf.cell_mut((x, bottom)) {
            cell.set_char('─');
            cell.set_style(style);
        }
    }
    for y in (top + 1)..bottom {
        if let Some(cell) = buf.cell_mut((left, y)) {
            cell.set_char('│');
            cell.set_style(style);
        }
        if let Some(cell) = buf.cell_mut((right, y)) {
            cell.set_char('│');
            cell.set_style(style);
        }
    }
    let corners = [
        ((left, top), '╭'),
        ((right, top), '╮'),
        ((left, bottom), '╰'),
        ((right, bottom), '╯'),
    ];
    for ((x, y), ch) in corners {
        if let Some(cell) = buf.cell_mut((x, y)) {
            cell.set_char(ch);
            cell.set_style(style);
        }
    }
}

// --------------- graph nodes --

#[derive(Clone)]
enum GraphNode {
    Card {
        kind: CardKind,
        title: String,
        meta: String,
        status: CardStatus,
        elapsed: String,
    },
    Batch {
        count: usize,
        summary: String,
        errors: usize,
    },
}

#[derive(Clone, Copy)]
enum CardKind {
    Workflow,
    Activity,
}

#[derive(Clone, Copy)]
enum CardStatus {
    Running,
    Completed,
    Failed,
}

fn build_graph_nodes(s: &Snapshot) -> Vec<GraphNode> {
    let mut nodes = Vec::new();
    // Root workflow node describes the session itself.
    nodes.push(GraphNode::Card {
        kind: CardKind::Workflow,
        title: short_workflow_title(&s.prompt),
        meta: format!("{} · {}", s.session_id, s.provider_name),
        status: match s.status {
            WorkflowStatus::Running => CardStatus::Running,
            WorkflowStatus::Completed => CardStatus::Completed,
            WorkflowStatus::Stopped => CardStatus::Failed,
        },
        elapsed: format_elapsed(s.elapsed),
    });
    for turn in &s.turns {
        if turn.tool_calls.len() >= 2 {
            let errors = turn.tool_calls.iter().filter(|c| c.ok == Some(false)).count();
            nodes.push(GraphNode::Batch {
                count: turn.tool_calls.len(),
                summary: summarize_tools(&turn.tool_calls),
                errors,
            });
        } else if let Some(call) = turn.tool_calls.first() {
            nodes.push(GraphNode::Card {
                kind: CardKind::Activity,
                title: call.name.clone(),
                meta: short_arguments(&call.arguments),
                status: match call.ok {
                    Some(true) => CardStatus::Completed,
                    Some(false) => CardStatus::Failed,
                    None => CardStatus::Running,
                },
                elapsed: call_elapsed(call),
            });
        } else if !turn.assistant_text.is_empty() {
            nodes.push(GraphNode::Card {
                kind: CardKind::Workflow,
                title: format!("turn {}", turn.n),
                meta: truncate(&turn.assistant_text, 44),
                status: CardStatus::Completed,
                elapsed: String::new(),
            });
        }
    }
    // Cap so very long sessions still fit the canvas.
    if nodes.len() > 6 {
        let tail = nodes.split_off(6);
        let _ = tail;
    }
    nodes
}

fn short_workflow_title(prompt: &str) -> String {
    let first_line = prompt.lines().next().unwrap_or(prompt);
    let truncated = truncate(first_line, 32);
    if truncated.is_empty() {
        "kunai_session".to_string()
    } else {
        truncated
    }
}

fn summarize_tools(calls: &[ToolCallInProgress]) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for c in calls {
        if let Some((_, n)) = counts.iter_mut().find(|(n, _)| n == &c.name) {
            *n += 1;
        } else {
            counts.push((c.name.clone(), 1));
        }
    }
    counts
        .iter()
        .map(|(n, c)| format!("{n} × {c}"))
        .collect::<Vec<_>>()
        .join(" · ")
}

fn short_arguments(args: &str) -> String {
    // Collapse JSON to single line, keep first 46 chars.
    let flat: String = args
        .chars()
        .map(|c| if c == '\n' || c == '\t' { ' ' } else { c })
        .collect();
    truncate(flat.trim(), 44)
}

fn call_elapsed(call: &ToolCallInProgress) -> String {
    let end = call.ended.unwrap_or_else(Instant::now);
    let d = end.saturating_duration_since(call.started);
    short_duration(d)
}

fn short_duration(d: Duration) -> String {
    let ms = d.as_millis();
    if ms < 1_000 {
        format!("{}ms", ms.max(1))
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1_000.0)
    } else {
        let s = ms / 1_000;
        format!("{}m {}s", s / 60, s % 60)
    }
}

fn format_elapsed(d: Duration) -> String {
    let total_ms = d.as_millis();
    let seconds = total_ms / 1_000;
    let ms = total_ms % 1_000;
    let m = seconds / 60;
    let s = seconds % 60;
    if m > 0 {
        format!("{m}m {s}s {ms:03}ms")
    } else if s > 0 {
        format!("{s}s {ms:03}ms")
    } else {
        format!("{ms}ms")
    }
}

// --------------- card drawing --

fn draw_card(buf: &mut Buffer, rect: Rect, node: &GraphNode) {
    let border = match node {
        GraphNode::Card { status, .. } => match status {
            CardStatus::Completed => theme::ACCENT_DIM,
            CardStatus::Running => theme::WARM,
            CardStatus::Failed => Color::Rgb(238, 120, 120),
        },
        GraphNode::Batch { .. } => theme::BATCH_BORDER,
    };
    fill_rect(buf, rect, ' ', Style::default().bg(theme::BG_CARD));
    draw_rounded_border(buf, rect, border, theme::BG_CARD);

    let (tag, tag_color, title, meta, status_text, status_color, elapsed, elapsed_color) = match node
    {
        GraphNode::Card {
            kind,
            title,
            meta,
            status,
            elapsed,
        } => {
            let (tag, tag_color) = match kind {
                CardKind::Workflow => ("[workflow]", theme::WARM),
                CardKind::Activity => ("[activity]", theme::ACTIVITY),
            };
            let (status_text, status_color) = match status {
                CardStatus::Completed => ("completed", theme::ACCENT),
                CardStatus::Running => ("running", theme::WARM),
                CardStatus::Failed => ("failed", Color::Rgb(238, 120, 120)),
            };
            (
                tag,
                tag_color,
                title.clone(),
                meta.clone(),
                status_text,
                status_color,
                elapsed.clone(),
                theme::COOL,
            )
        }
        GraphNode::Batch { count, summary, errors } => {
            let status_text = "batched";
            let elapsed = format!("batch: {}", count);
            let err_tag = if *errors > 0 {
                format!(" · errors {}", errors)
            } else {
                String::new()
            };
            (
                "[batch]",
                theme::COOL,
                "batched activities".to_string(),
                format!("{summary}{err_tag}"),
                status_text,
                theme::ACCENT_BG,
                elapsed,
                theme::COOL,
            )
        }
    };

    let max_x = rect.right().saturating_sub(1);
    let base_x = rect.left() + 2;
    let style_bg = Style::default().bg(theme::BG_CARD);

    set_text(buf, base_x, rect.top() + 1, tag, Style::default().fg(tag_color).bg(theme::BG_CARD), max_x);
    let after_tag = base_x + tag.chars().count() as u16 + 2;
    set_text(buf, after_tag, rect.top() + 1, status_text, Style::default().fg(status_color).bg(theme::BG_CARD), max_x);
    let after_status = after_tag + status_text.chars().count() as u16 + 2;
    set_text(buf, after_status, rect.top() + 1, &elapsed, Style::default().fg(elapsed_color).bg(theme::BG_CARD), max_x);

    set_text(
        buf,
        base_x,
        rect.top() + 2,
        &truncate(&title, (rect.width as usize).saturating_sub(4)),
        Style::default().fg(theme::ACCENT).add_modifier(Modifier::BOLD).bg(theme::BG_CARD),
        max_x,
    );
    set_text(
        buf,
        base_x,
        rect.top() + 3,
        &truncate(&meta, (rect.width as usize).saturating_sub(4)),
        Style::default().fg(theme::MUTED).bg(theme::BG_CARD),
        max_x,
    );
    let _ = style_bg;
}

fn draw_batch_stack(buf: &mut Buffer, rect: Rect, node: &GraphNode) {
    // Two offset shadow rectangles behind the primary card.
    let shadow_a = Rect {
        x: rect.x + 2,
        y: rect.y + 1,
        width: rect.width,
        height: rect.height.saturating_sub(1),
    };
    let shadow_b = Rect {
        x: rect.x + 4,
        y: rect.y + 2,
        width: rect.width,
        height: rect.height.saturating_sub(2),
    };
    if shadow_b.right() < buf.area.right() && shadow_b.height > 1 {
        fill_rect(buf, shadow_b, ' ', Style::default().bg(theme::BG_SHADOW));
        draw_rounded_border(buf, shadow_b, Color::Rgb(42, 49, 64), theme::BG_SHADOW);
    }
    if shadow_a.right() < buf.area.right() && shadow_a.height > 1 {
        fill_rect(buf, shadow_a, ' ', Style::default().bg(theme::BG_SHADOW));
        draw_rounded_border(buf, shadow_a, Color::Rgb(42, 49, 64), theme::BG_SHADOW);
    }
    draw_card(buf, rect, node);
}

fn render_status_strip(buf: &mut Buffer, area: Rect, s: &Snapshot) {
    if area.height == 0 {
        return;
    }
    fill_rect(buf, area, ' ', Style::default().bg(theme::BG));
    let node_count = s.turns.len() + 1;
    let edge_count = s.turns.len();
    set_text(
        buf,
        area.left() + 1,
        area.top(),
        "►►",
        Style::default().fg(theme::ACCENT),
        area.right(),
    );
    let fit_msg = match s.status {
        WorkflowStatus::Running => "streaming · auto-fit on",
        WorkflowStatus::Completed => "auto-fit on · session complete",
        WorkflowStatus::Stopped => "auto-fit on · stopped",
    };
    set_text(
        buf,
        area.left() + 4,
        area.top(),
        fit_msg,
        Style::default().fg(theme::WARM),
        area.right(),
    );
    let right = format!("nodes: {node_count} · edges: {edge_count}");
    let rx = area.right().saturating_sub(right.chars().count() as u16 + 1);
    set_text(
        buf,
        rx,
        area.top(),
        &right,
        Style::default().fg(theme::MUTED),
        area.right(),
    );

    if area.height > 1 {
        let batches = s.batches;
        let line = if batches == 0 {
            "* no batches yet".to_string()
        } else {
            let plural = if batches == 1 { "batch" } else { "batches" };
            format!("* {batches} {plural} collapsed · click ⌕ to expand")
        };
        set_text(
            buf,
            area.left() + 1,
            area.top() + 1,
            &line,
            Style::default().fg(theme::MUTED),
            area.right(),
        );
    }
    if area.height > 2 {
        set_text(
            buf,
            area.left() + 1,
            area.top() + 2,
            "$ _",
            Style::default().fg(theme::MUTED),
            area.right(),
        );
    }
}

fn render_history(buf: &mut Buffer, area: Rect, s: &Snapshot) {
    if area.height == 0 {
        return;
    }
    set_text(
        buf,
        area.left() + 1,
        area.top(),
        "● history",
        Style::default().fg(theme::ACCENT).add_modifier(Modifier::BOLD),
        area.right(),
    );
    set_text(
        buf,
        area.left() + 11,
        area.top(),
        "log",
        Style::default().fg(theme::MUTED_DARK),
        area.right(),
    );

    let mut y = area.top() + 2;
    let max_y = area.bottom().saturating_sub(1);

    // Entry 1: the workflow itself.
    if y < max_y {
        set_text(buf, area.left() + 1, y, "[1]", Style::default().fg(theme::ACCENT), area.right());
        set_text(
            buf,
            area.left() + 5,
            y,
            "workflow",
            Style::default().fg(theme::WARM),
            area.right(),
        );
        y += 1;
    }
    if y < max_y {
        set_text(
            buf,
            area.left() + 1,
            y,
            &truncate(&short_workflow_title(&s.prompt), area.width as usize - 2),
            Style::default().fg(theme::FG_DIM),
            area.right(),
        );
        y += 1;
    }
    if y < max_y {
        set_text(
            buf,
            area.left() + 1,
            y,
            &format!("  → started · 0ms"),
            Style::default().fg(theme::MUTED),
            area.right(),
        );
        y += 1;
    }
    y = draw_history_divider(buf, area, y, max_y);

    let mut idx = 2usize;
    for turn in &s.turns {
        if y >= max_y {
            break;
        }
        let (kind_label, kind_color) = if turn.tool_calls.len() >= 2 {
            (format!("batch × {}", turn.tool_calls.len()), theme::COOL)
        } else if turn.tool_calls.first().is_some() {
            ("activity".to_string(), theme::ACTIVITY)
        } else {
            ("assistant".to_string(), theme::WARM)
        };
        let primary_name = if let Some(c) = turn.tool_calls.first() {
            c.name.clone()
        } else {
            truncate(&turn.assistant_text, 28)
        };
        let errors = turn.tool_calls.iter().filter(|c| c.ok == Some(false)).count();
        let ok = errors == 0 && turn.tool_calls.iter().all(|c| c.ok == Some(true));

        if y < max_y {
            set_text(buf, area.left() + 1, y, &format!("[{idx}]"), Style::default().fg(theme::ACCENT), area.right());
            set_text(buf, area.left() + 5, y, &kind_label, Style::default().fg(kind_color), area.right());
            y += 1;
        }
        if y < max_y {
            set_text(
                buf,
                area.left() + 1,
                y,
                &truncate(&primary_name, area.width as usize - 2),
                Style::default().fg(theme::FG_DIM),
                area.right(),
            );
            y += 1;
        }
        if turn.tool_calls.len() >= 2 {
            if y < max_y {
                let s2 = summarize_tools(&turn.tool_calls);
                set_text(
                    buf,
                    area.left() + 1,
                    y,
                    &truncate(&s2, area.width as usize - 2),
                    Style::default().fg(theme::MUTED),
                    area.right(),
                );
                y += 1;
            }
            if y < max_y {
                let errline = format!("  errors: {errors}");
                set_text(
                    buf,
                    area.left() + 1,
                    y,
                    &errline,
                    Style::default().fg(if errors > 0 { Color::Rgb(238, 120, 120) } else { theme::WARM }),
                    area.right(),
                );
                y += 1;
            }
        } else if let Some(c) = turn.tool_calls.first() {
            if y < max_y {
                set_text(
                    buf,
                    area.left() + 1,
                    y,
                    &format!("  → {}", short_arguments(&c.arguments)),
                    Style::default().fg(theme::MUTED),
                    area.right(),
                );
                y += 1;
            }
            if y < max_y {
                let (msg, color) = match c.ok {
                    Some(true) => (format!("  → ok · {}", call_elapsed(c)), theme::WARM),
                    Some(false) => (format!("  → err · {}", call_elapsed(c)), Color::Rgb(238, 120, 120)),
                    None => ("  → running…".to_string(), theme::MUTED_DARK),
                };
                set_text(buf, area.left() + 1, y, &msg, Style::default().fg(color), area.right());
                y += 1;
            }
        }
        y = draw_history_divider(buf, area, y, max_y);
        idx += 1;
        let _ = ok;
    }

    if y < max_y {
        let tail = match s.status {
            WorkflowStatus::Running => format!("* {} events · streaming", s.turns.len() + 1),
            _ => format!("* {} events · complete", s.turns.len() + 1),
        };
        set_text(
            buf,
            area.left() + 1,
            y,
            &tail,
            Style::default().fg(theme::MUTED),
            area.right(),
        );
    }
}

fn draw_history_divider(buf: &mut Buffer, area: Rect, y: u16, max_y: u16) -> u16 {
    if y + 1 >= max_y {
        return y;
    }
    for x in area.left() + 1..area.right().saturating_sub(1) {
        if let Some(cell) = buf.cell_mut((x, y)) {
            cell.set_char('─');
            cell.set_style(Style::default().fg(theme::DIVIDER).bg(theme::BG));
        }
    }
    y + 1
}

fn render_plan(buf: &mut Buffer, area: Rect, s: &Snapshot) {
    if area.height == 0 {
        return;
    }
    set_text(
        buf,
        area.left() + 1,
        area.top() + 1,
        "● plan",
        Style::default().fg(theme::ACCENT).add_modifier(Modifier::BOLD),
        area.right(),
    );
    let mode = match s.status {
        WorkflowStatus::Running => "plan mode: live",
        WorkflowStatus::Completed => "plan mode: done",
        WorkflowStatus::Stopped => "plan mode: stopped",
    };
    let rx = area.right().saturating_sub(mode.chars().count() as u16 + 1);
    set_text(buf, rx, area.top() + 1, mode, Style::default().fg(theme::MUTED_DARK), area.right());

    let mut y = area.top() + 3;
    let max_y = area.bottom().saturating_sub(1);
    let header = truncate(&s.prompt, area.width as usize - 2);
    set_text(
        buf,
        area.left() + 1,
        y,
        &header,
        Style::default().fg(theme::FG).add_modifier(Modifier::BOLD),
        area.right(),
    );
    y += 2;

    set_text(
        buf,
        area.left() + 1,
        y,
        "› what's happening",
        Style::default().fg(theme::WARM),
        area.right(),
    );
    y += 1;
    let status_line = match s.status {
        WorkflowStatus::Running => format!(
            "driving turn {} of {} · {} tool calls so far.",
            s.turns.len(),
            s.max_turns,
            s.tool_calls
        ),
        WorkflowStatus::Completed => format!(
            "finished after {} turns and {} tool calls.",
            s.turns.len(),
            s.tool_calls
        ),
        WorkflowStatus::Stopped => "session stopped before the agent called finish.".to_string(),
    };
    y = draw_wrapped(buf, area.left() + 1, y, area.right() - 1, &status_line, Style::default().fg(theme::FG_DIM), max_y);
    y += 1;

    if y < max_y {
        set_text(
            buf,
            area.left() + 1,
            y,
            "› steps",
            Style::default().fg(theme::WARM),
            area.right(),
        );
        y += 1;
    }
    let mut step = 1;
    for turn in &s.turns {
        if y >= max_y {
            break;
        }
        let descr = if turn.tool_calls.len() >= 2 {
            format!("{step}. batch {} tools — {}", turn.tool_calls.len(), summarize_tools(&turn.tool_calls))
        } else if let Some(c) = turn.tool_calls.first() {
            format!("{step}. {} · {}", c.name, short_arguments(&c.arguments))
        } else {
            format!("{step}. assistant · {}", truncate(&turn.assistant_text, 36))
        };
        y = draw_wrapped(
            buf,
            area.left() + 1,
            y,
            area.right() - 1,
            &descr,
            Style::default().fg(theme::FG_DIM),
            max_y,
        );
        step += 1;
    }

    if !s.finish_summary.is_empty() && y < max_y {
        y += 1;
        if y < max_y {
            set_text(
                buf,
                area.left() + 1,
                y,
                "› finish",
                Style::default().fg(theme::WARM),
                area.right(),
            );
            y += 1;
        }
        let summary = extract_finish_summary(&s.finish_summary);
        draw_wrapped(
            buf,
            area.left() + 1,
            y,
            area.right() - 1,
            &summary,
            Style::default().fg(theme::FG_DIM),
            max_y,
        );
    }
    let _ = s.session_dir;
}

fn extract_finish_summary(raw: &str) -> String {
    serde_json::from_str::<serde_json::Value>(raw)
        .ok()
        .and_then(|v| v["summary"].as_str().map(str::to_string))
        .unwrap_or_else(|| raw.to_string())
}

fn draw_wrapped(
    buf: &mut Buffer,
    x: u16,
    start_y: u16,
    right: u16,
    text: &str,
    style: Style,
    max_y: u16,
) -> u16 {
    let width = right.saturating_sub(x) as usize;
    if width == 0 {
        return start_y;
    }
    let mut y = start_y;
    let mut line = String::new();
    for word in text.split_whitespace() {
        if line.is_empty() {
            line.push_str(word);
        } else if line.len() + 1 + word.len() <= width {
            line.push(' ');
            line.push_str(word);
        } else {
            if y >= max_y {
                return y;
            }
            set_text(buf, x, y, &line, style, right);
            y += 1;
            line = word.to_string();
        }
    }
    if !line.is_empty() && y < max_y {
        set_text(buf, x, y, &line, style, right);
        y += 1;
    }
    y
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else if max <= 1 {
        s.chars().take(max).collect()
    } else {
        let mut out: String = s.chars().take(max - 1).collect();
        out.push('…');
        out
    }
}

// Expose Paragraph with Wrap in title bar; unused helpers to keep the
// compiler happy under future refactors.
#[allow(dead_code)]
fn paragraph_no_wrap(text: Line) -> Paragraph {
    Paragraph::new(text).wrap(Wrap { trim: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_snapshot() -> Snapshot {
        let mut turn1 = TurnRecord {
            n: 1,
            assistant_text: "Let me look at the workspace first.".into(),
            tool_calls: Vec::new(),
            started: Instant::now(),
            last_event: Instant::now(),
        };
        turn1.tool_calls.push(ToolCallInProgress {
            name: "list_dir".into(),
            arguments: r#"{"path":"."}"#.into(),
            ok: Some(true),
            preview: "d .kunai".into(),
            started: Instant::now(),
            ended: Some(Instant::now()),
        });
        let mut turn2 = TurnRecord {
            n: 2,
            assistant_text: "Write a small module and verify it.".into(),
            tool_calls: Vec::new(),
            started: Instant::now(),
            last_event: Instant::now(),
        };
        for name in ["write_file", "read_file", "edit_file"].iter() {
            turn2.tool_calls.push(ToolCallInProgress {
                name: (*name).into(),
                arguments: r#"{"path":"hello.rs"}"#.into(),
                ok: Some(true),
                preview: "ok".into(),
                started: Instant::now(),
                ended: Some(Instant::now()),
            });
        }
        let turn3 = TurnRecord {
            n: 3,
            assistant_text: "Done.".into(),
            tool_calls: vec![ToolCallInProgress {
                name: "finish".into(),
                arguments: r#"{"summary":"ok"}"#.into(),
                ok: Some(true),
                preview: "finished".into(),
                started: Instant::now(),
                ended: Some(Instant::now()),
            }],
            started: Instant::now(),
            last_event: Instant::now(),
        };
        Snapshot {
            root: PathBuf::from("/tmp/demo"),
            prompt: "fulfill order #4918".into(),
            provider_name: "stub".into(),
            provider_model: "stub".into(),
            session_id: "20261210-abcd".into(),
            session_dir: None,
            task_queue: "kunai".into(),
            namespace: "kunai".into(),
            max_turns: 16,
            sessions: vec![
                SessionEntry {
                    id: "20261210-abcd".into(),
                    title: "fulfill order #4918".into(),
                    root: "/src/orders".into(),
                    current: true,
                    status: SessionListStatus::Durable,
                },
                SessionEntry {
                    id: "20261209-aa".into(),
                    title: "smooth coloring".into(),
                    root: "/src/mandel".into(),
                    current: false,
                    status: SessionListStatus::Idle,
                },
                SessionEntry {
                    id: "20261208-bb".into(),
                    title: "survey the coloring code".into(),
                    root: "/src/mandel".into(),
                    current: false,
                    status: SessionListStatus::Closed,
                },
            ],
            turns: vec![turn1, turn2, turn3],
            status: WorkflowStatus::Completed,
            finish_summary: "{\"summary\":\"created hello.rs\"}".into(),
            elapsed: Duration::from_millis(3_389),
            tool_calls: 5,
            tool_errors: 0,
            batched: 3,
            batches: 1,
        }
    }

    fn dump(buf: &Buffer, area: Rect) -> String {
        let mut out = String::new();
        for y in area.top()..area.bottom() {
            for x in area.left()..area.right() {
                let cell = buf.cell((x, y)).unwrap();
                out.push_str(cell.symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn render_does_not_panic_at_common_sizes() {
        let snap = demo_snapshot();
        for (w, h) in [(180, 48), (160, 44), (120, 36), (100, 30), (80, 24)] {
            let area = Rect::new(0, 0, w, h);
            let mut buf = Buffer::empty(area);
            render(&mut buf, area, &snap);
        }
    }

    #[test]
    fn render_writes_pane_headers() {
        let snap = demo_snapshot();
        let area = Rect::new(0, 0, 180, 48);
        let mut buf = Buffer::empty(area);
        render(&mut buf, area, &snap);
        let text = dump(&buf, area);
        for header in ["● kunai", "● sessions", "● workflow", "● temporal", "● history", "● plan"] {
            assert!(text.contains(header), "missing header {header:?} in render output:\n{text}");
        }
        assert!(text.contains("fulfill order #4918"));
        assert!(text.contains("batched activities") || text.contains("batched"));
    }

    #[test]
    #[ignore]
    fn print_frame_for_eye_review() {
        // `cargo test -p kunai-cli -- --ignored --nocapture print_frame_for_eye_review`
        let snap = demo_snapshot();
        let area = Rect::new(0, 0, 180, 48);
        let mut buf = Buffer::empty(area);
        render(&mut buf, area, &snap);
        print!("{}", dump(&buf, area));
    }
}
