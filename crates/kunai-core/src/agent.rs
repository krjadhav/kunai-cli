//! The tool loop: provider request -> execute tool calls -> feed results back,
//! until the model calls `finish`, replies without tools, or the turn budget
//! runs out. Designed to keep plowing through errors: a bad
//! tool call becomes an error result the model can see and recover from.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::provider::{Message, Provider};
use crate::session::Session;
use crate::tools::{self, ToolCtx};
use crate::workspace::Workspace;

/// One executed tool call, with its result (or error text).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolExec {
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub result: String,
    pub ok: bool,
}

/// One provider round-trip and everything it triggered.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Turn {
    pub n: usize,
    pub reply_text: String,
    pub tool_calls: Vec<ToolExec>,
    pub finished: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub turns: usize,
    pub provider_requests: usize,
    pub tool_calls: usize,
    pub tool_errors: usize,
    pub finished: bool,
    pub finish_summary: String,
}

/// Live events for front-ends (CLI prints them, GPUI renders them).
#[derive(Debug, Clone)]
pub enum Event {
    AssistantText { turn: usize, text: String },
    ToolCall { turn: usize, name: String, arguments: String },
    ToolResult { turn: usize, name: String, ok: bool, preview: String },
}

pub const SYSTEM_PROMPT: &str = "\
You are Kunai, an autonomous coding agent operating inside a single workspace \
root. Use the provided tools to read, write, and edit files, list directories, \
and search. Every path is relative to the workspace root. Make focused edits, \
verify your work by reading files back, and call `finish` with a summary when \
the task is complete. If a tool call fails, read the error, adjust, and try \
again — do not give up.";

pub struct Agent<'a> {
    pub provider: &'a dyn Provider,
    pub ws: Workspace,
    pub max_turns: usize,
    pub allow_bash: bool,
    pub bash_timeout_secs: u64,
    pub events: Option<UnboundedSender<Event>>,
}

impl<'a> Agent<'a> {
    pub fn new(provider: &'a dyn Provider, root: &Path) -> Result<Self> {
        Ok(Self {
            provider,
            ws: Workspace::new(root).context("workspace")?,
            max_turns: 32,
            allow_bash: false,
            bash_timeout_secs: 60,
            events: None,
        })
    }

    pub async fn run(&self, prompt: &str, session: Option<&Session>) -> Result<RunSummary> {
        let mut messages = vec![Message::system(SYSTEM_PROMPT)];
        self.run_continuation(&mut messages, prompt, session, 0).await
    }

    /// Append `user_prompt` to `messages` and drive the tool loop until the
    /// model calls `finish`, replies without tool calls, or `max_turns` is
    /// reached. `start_turn` is the running turn count across prior
    /// conversation sends so event/session turn numbers stay continuous.
    pub async fn run_continuation(
        &self,
        messages: &mut Vec<Message>,
        user_prompt: &str,
        session: Option<&Session>,
        start_turn: usize,
    ) -> Result<RunSummary> {
        messages.push(Message::user(user_prompt));
        let ctx = ToolCtx { ws: &self.ws, allow_bash: self.allow_bash, bash_timeout_secs: self.bash_timeout_secs };
        let schemas = tools::builtin_schemas(self.allow_bash);

        let mut total_tool_calls = 0usize;
        let mut tool_errors = 0usize;
        let mut provider_requests = 0usize;
        let mut turns_run = 0usize;
        let mut finished = false;
        let mut finish_summary = String::new();

        for step in 1..=self.max_turns {
            let n = start_turn + step;
            provider_requests += 1;
            turns_run += 1;
            let reply = self
                .provider
                .complete(&messages, &schemas)
                .await
                .with_context(|| format!("provider request failed on turn {n}"))?;

            if !reply.text.trim().is_empty() {
                if let Some(tx) = &self.events {
                    let _ = tx.send(Event::AssistantText { turn: n, text: reply.text.clone() });
                }
            }

            let mut turn = Turn { n, reply_text: reply.text.clone(), tool_calls: Vec::new(), finished: false };

            if reply.tool_calls.is_empty() {
                // Model answered without acting: treat as done to avoid loops.
                finished = true;
                finish_summary = reply.text.clone();
                if let Some(s) = session {
                    s.append_turn(&turn)?;
                }
                break;
            }

            // Record the assistant's request so providers with strict tool
            // APIs can correlate results (OpenAI tool_call_id, Anthropic id).
            let call_value = json!(reply.tool_calls.iter().map(|c| json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments }
                })).collect::<Vec<_>>());
            messages.push(Message::assistant_tools(reply.text.clone(), call_value));

            for call in &reply.tool_calls {
                total_tool_calls += 1;
                let (result, ok) = match serde_json::from_str::<Value>(&call.arguments) {
                    Ok(args) => match tools::dispatch(&ctx, &call.name, &args).await {
                        Ok(r) => (r, true),
                        Err(e) => (format!("error: {e:#}"), false),
                    },
                    Err(e) => (
                        format!("error: invalid JSON arguments: {e}. Fix the tool call and retry."),
                        false,
                    ),
                };
                if !ok {
                    tool_errors += 1;
                }
                if let Some(tx) = &self.events {
                    let _ = tx.send(Event::ToolCall {
                        turn: n,
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                    });
                    let _ = tx.send(Event::ToolResult {
                        turn: n,
                        name: call.name.clone(),
                        ok,
                        preview: result.chars().take(300).collect(),
                    });
                }
                messages.push(Message::tool(&call.id, &call.name, &result));
                turn.tool_calls.push(ToolExec {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                    result,
                    ok,
                });
            }

            let saw_finish = reply.tool_calls.iter().any(|c| c.name == "finish");
            if saw_finish {
                finished = true;
                finish_summary = turn
                    .tool_calls
                    .iter()
                    .find(|c| c.name == "finish")
                    .map(|c| c.result.clone())
                    .unwrap_or_default();
                turn.finished = true;
            }
            if let Some(s) = session {
                s.append_turn(&turn)?;
            }
            if saw_finish {
                break;
            }
        }

        Ok(RunSummary {
            turns: turns_run,
            provider_requests,
            tool_calls: total_tool_calls,
            tool_errors,
            finished,
            finish_summary,
        })
    }
}
