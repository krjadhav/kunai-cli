//! The tool loop: provider request -> execute tool calls -> feed results back,
//! until the model calls `finish`, replies without tools, or the turn budget
//! runs out. Designed to keep plowing through errors: a bad
//! tool call becomes an error result the model can see and recover from.
//!
//! Every execution decision passes through the verified policy kernel
//! (`kunai_policy`): the model *proposes* provider requests and tool calls,
//! the kernel admits, denies, defers, retries, or demands approval, and only
//! the kernel's [`kunai_policy::Effect`]s are executed. The kernel journal is
//! persisted alongside the session transcript, so a crashed run can be
//! replayed to its exact decision state.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc::UnboundedSender;

use kunai_policy::{
    ActionKind, DenyReason, Effect, KernelEvent, PolicyConfig, Verdict,
};

use crate::policy::PolicyRuntime;
use crate::provider::{Message, Provider, ToolCall};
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
    /// Why the run stopped, in kernel vocabulary: `finished`,
    /// `budget exhausted`, `model stopped`, `cancelled`, or `failed`.
    pub stop_reason: String,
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
    /// Optional policy override. `None` uses harness defaults aligned with
    /// `max_turns`/`allow_bash`.
    pub policy_config: Option<PolicyConfig>,
    /// Optional approval hook consulted when the policy demands approval for
    /// a tool call. Returns true to grant. `None` (or a denial) fails closed:
    /// the action is not executed.
    pub approver: Option<Arc<dyn Fn(&ToolCall) -> bool + Send + Sync>>,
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
            policy_config: None,
            approver: None,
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

        let config = self
            .policy_config
            .clone()
            .unwrap_or_else(|| PolicyConfig::for_harness(self.allow_bash, self.max_turns as u64));
        let journal_path = session.map(|s| s.dir().join("policy_journal.jsonl"));
        let mut rt = PolicyRuntime::create(config, journal_path)?;
        let started = Instant::now();

        // Crash recovery: re-execute idempotent actions that were in flight
        // when the previous process died, and report their outcomes. The
        // kernel marks non-idempotent ones UnknownOutcome and never re-runs
        // them; the model sees the error on the next turn.
        if rt.recovered() {
            for effect in rt.reconcile() {
                let (result, ok) = self.run_effect(&ctx, &effect).await;
                rt.handle(KernelEvent::Outcome {
                    id: effect.id,
                    ok,
                    error: if ok { None } else { Some(result.clone()) },
                    summary: None,
                })?;
            }
        }

        let mut total_tool_calls = 0usize;
        let mut tool_errors = 0usize;
        let mut provider_requests = 0usize;
        let mut turns_run = 0usize;

        for step in 1..=self.max_turns {
            let n = start_turn + step;
            let heartbeat = rt.handle(KernelEvent::Heartbeat {
                now_ms: started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
            })?;
            if heartbeat.halt.is_some() {
                break; // wall-clock budget spent
            }

            // --- provider request: proposed to the kernel, never assumed ---
            let pid = rt.alloc_id();
            let resp = rt.handle(KernelEvent::Propose {
                id: pid,
                kind: ActionKind::Provider,
                tool: "provider".to_string(),
                arguments: n.to_string(),
                idempotent: true,
                deps: Vec::new(),
            })?;
            match resp.verdict {
                Some(Verdict::Approved { .. }) => {}
                Some(Verdict::Denied { reason: DenyReason::BudgetExhausted, .. }) => break,
                Some(Verdict::Denied { reason, .. }) => {
                    anyhow::bail!("provider request denied on turn {n}: {}", deny_text(reason));
                }
                other => anyhow::bail!("unexpected provider verdict on turn {n}: {other:?}"),
            }

            provider_requests += 1;
            turns_run += 1;
            let reply = self.complete_with_retries(&mut rt, pid, messages, &schemas, n).await?;

            if !reply.text.trim().is_empty() {
                if let Some(tx) = &self.events {
                    let _ = tx.send(Event::AssistantText { turn: n, text: reply.text.clone() });
                }
            }

            let mut turn = Turn { n, reply_text: reply.text.clone(), tool_calls: Vec::new(), finished: false };

            if reply.tool_calls.is_empty() {
                // Model answered without acting: treat as done to avoid loops.
                rt.handle(KernelEvent::ModelDone)?;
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

            // Tool calls within a turn depend on the turn's earlier calls:
            // a crash mid-turn cannot replay later mutations without their
            // predecessors.
            let mut deps: Vec<u64> = Vec::new();
            for call in &reply.tool_calls {
                total_tool_calls += 1;
                let (result, ok) = self.admit_and_run(&mut rt, &ctx, call, &mut deps, n).await;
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
                turn.finished = true;
            }
            if let Some(s) = session {
                s.append_turn(&turn)?;
            }
            if saw_finish {
                break;
            }
        }

        // Wind down through the kernel: it refuses to stop while any action
        // is unresolved, and it records the honest stop reason.
        let stop = rt.handle(KernelEvent::RequestStop)?;
        let (finished, finish_summary, stop_reason) = match stop.status {
            kunai_policy::AgentStatus::Completed => match rt.kernel.stop_reason() {
                kunai_policy::StopReason::Finished => (true, rt.kernel.finish_summary().to_string(), "finished"),
                kunai_policy::StopReason::BudgetExhausted => (false, String::new(), "budget exhausted"),
                kunai_policy::StopReason::ModelStopped => {
                    let text = messages
                        .last()
                        .map(|m| m.content.clone())
                        .unwrap_or_default();
                    (true, text, "model stopped")
                }
                // No stop flag was set: the loop hit the driver-level turn
                // cap, which is the turn budget.
                _ => (false, String::new(), "budget exhausted"),
            },
            kunai_policy::AgentStatus::Failed => (false, String::new(), "failed"),
            kunai_policy::AgentStatus::Cancelled => (false, String::new(), "cancelled"),
            _ => (false, String::new(), "stopped"),
        };

        Ok(RunSummary {
            turns: turns_run,
            provider_requests,
            tool_calls: total_tool_calls,
            tool_errors,
            finished,
            finish_summary,
            stop_reason: stop_reason.to_string(),
        })
    }

    /// Provider request with kernel-bounded retries: the kernel classifies
    /// each failure and hands out `Retry` verdicts (bounded by the retry
    /// budget and per-action attempt limits) or refuses to retry.
    async fn complete_with_retries(
        &self,
        rt: &mut PolicyRuntime,
        pid: u64,
        messages: &[Message],
        schemas: &[Value],
        n: usize,
    ) -> Result<crate::provider::Reply> {
        loop {
            match self.provider.complete(messages, schemas).await {
                Ok(reply) => {
                    rt.handle(KernelEvent::Outcome { id: pid, ok: true, error: None, summary: None })?;
                    return Ok(reply);
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    let resp = rt.handle(KernelEvent::Outcome {
                        id: pid,
                        ok: false,
                        error: Some(msg.clone()),
                        summary: None,
                    })?;
                    match resp.verdict {
                        Some(Verdict::Retry { delay_ms, .. }) => {
                            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        }
                        _ => anyhow::bail!("provider request failed on turn {n}: {msg}"),
                    }
                }
            }
        }
    }

    /// Propose one tool call to the kernel and, on admission, execute it —
    /// including the approval dance and kernel-bounded retries. Returns the
    /// result text and success flag exactly as the model should see them.
    async fn admit_and_run(
        &self,
        rt: &mut PolicyRuntime,
        ctx: &ToolCtx<'_>,
        call: &ToolCall,
        deps: &mut Vec<u64>,
        turn: usize,
    ) -> (String, bool) {
        // Invalid JSON is a model error, not an execution: no effect exists,
        // so nothing bypasses the policy boundary by short-circuiting here.
        if let Err(e) = serde_json::from_str::<Value>(&call.arguments) {
            let msg = format!("error: invalid JSON arguments: {e}. Fix the tool call and retry.");
            deps.push(record_denied(rt, turn, &call.name));
            return (msg, false);
        }
        let id = rt.alloc_id();
        let resp = match rt.handle(KernelEvent::Propose {
            id,
            kind: ActionKind::Tool,
            tool: call.name.clone(),
            arguments: call.arguments.clone(),
            idempotent: call.name != "bash",
            deps: deps.clone(),
        }) {
            Ok(r) => r,
            Err(e) => return (format!("error: policy journal failed: {e:#}"), false),
        };
        let approved = match resp.verdict {
            Some(Verdict::Approved { .. }) => true,
            Some(Verdict::RequireApproval { nonce, fingerprint, .. }) => {
                let granted = self
                    .approver
                    .as_ref()
                    .map(|f| f(call))
                    .unwrap_or(false);
                match rt.handle(KernelEvent::DecideApproval { nonce, id, fingerprint, granted }) {
                    Ok(r2) => matches!(r2.verdict, Some(Verdict::Approved { .. })),
                    Err(_) => false,
                }
            }
            Some(Verdict::Denied { reason, .. }) => {
                deps.push(record_denied(rt, turn, &call.name));
                return (deny_text(reason).to_string(), false);
            }
            Some(Verdict::RejectedLoop { .. }) => {
                deps.push(record_denied(rt, turn, &call.name));
                return ("error: identical call rejected: the same tool call was already executed too many times".to_string(), false);
            }
            Some(Verdict::Deferred { missing, .. }) => {
                deps.push(record_denied(rt, turn, &call.name));
                return (format!("error: deferred: dependency actions {missing:?} did not complete"), false);
            }
            Some(Verdict::Retry { .. }) => {
                // A retry verdict on a fresh proposal is not a legal kernel
                // state; treat defensively as a denial.
                deps.push(record_denied(rt, turn, &call.name));
                return ("error: unexpected policy retry".to_string(), false);
            }
            None => {
                deps.push(record_denied(rt, turn, &call.name));
                return ("error: no policy verdict".to_string(), false);
            }
        };
        if !approved {
            deps.push(record_denied(rt, turn, &call.name));
            return ("error: action was not approved".to_string(), false);
        }
        deps.push(id);
        let effect = Effect {
            id,
            kind: ActionKind::Tool,
            tool: call.name.clone(),
            arguments: call.arguments.clone(),
        };
        self.run_effect_with_retries(rt, ctx, &effect, call).await
    }

    /// Execute an admitted effect, honoring kernel Retry verdicts (bounded by
    /// the retry budget and per-action attempt limits; non-idempotent tools
    /// are never retried by the kernel).
    async fn run_effect_with_retries(
        &self,
        rt: &mut PolicyRuntime,
        ctx: &ToolCtx<'_>,
        effect: &Effect,
        call: &ToolCall,
    ) -> (String, bool) {
        loop {
            let (result, ok) = self.run_effect(ctx, effect).await;
            if ok {
                let summary = if call.name == "finish" {
                    serde_json::from_str::<Value>(&call.arguments)
                        .ok()
                        .and_then(|v| v["summary"].as_str().map(str::to_string))
                } else {
                    None
                };
                let _ = rt.handle(KernelEvent::Outcome { id: effect.id, ok: true, error: None, summary });
                return (result, true);
            }
            let resp = match rt.handle(KernelEvent::Outcome {
                id: effect.id,
                ok: false,
                error: Some(result.clone()),
                summary: None,
            }) {
                Ok(r) => r,
                Err(_) => return (result, false),
            };
            match resp.verdict {
                Some(Verdict::Retry { delay_ms, .. }) => {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
                _ => return (result, false),
            }
        }
    }

    /// The only place tool effects actually execute.
    async fn run_effect(&self, ctx: &ToolCtx<'_>, effect: &Effect) -> (String, bool) {
        let args = match serde_json::from_str::<Value>(&effect.arguments) {
            Ok(a) => a,
            Err(e) => return (format!("error: invalid JSON arguments: {e}"), false),
        };
        match tools::dispatch(ctx, &effect.tool, &args).await {
            Ok(r) => (r, true),
            Err(e) => (format!("error: {e:#}"), false),
        }
    }
}

/// Record a placeholder denied action so later dependency edges in the same
/// turn have something to point at. The action never executes: whatever the
/// proposal verdict, an immediate terminal outcome keeps the ledger complete
/// (a bare `Denied` verdict for an allowed tool would otherwise leave an
/// open action and stall mandatory completion).
fn record_denied(rt: &mut PolicyRuntime, _turn: usize, tool: &str) -> u64 {
    let id = rt.alloc_id();
    let _ = rt.handle(KernelEvent::Propose {
        id,
        kind: ActionKind::Tool,
        tool: tool.to_string(),
        arguments: String::new(),
        idempotent: true,
        deps: Vec::new(),
    });
    // The placeholder never executed; an UnknownOutcome classification makes
    // it terminal without charging the tool's circuit breaker or retry
    // machinery.
    let _ = rt.handle(KernelEvent::Outcome {
        id,
        ok: false,
        error: Some("outcome unknown: dependency placeholder did not execute".to_string()),
        summary: None,
    });
    id
}

fn deny_text(reason: DenyReason) -> &'static str {
    match reason {
        DenyReason::Permission => "error: action denied by permission policy",
        DenyReason::CircuitOpen => "error: resource circuit breaker is open; try a different approach",
        DenyReason::BudgetExhausted => "error: run budget exhausted",
        DenyReason::Suspended => "error: run is suspended",
        DenyReason::NotRunning => "error: run is not accepting work",
        DenyReason::Cancelled => "error: run is cancelled",
        DenyReason::Terminal => "error: run has already ended",
        DenyReason::DuplicateId => "error: duplicate action id",
        DenyReason::CapabilityNotGranted => "error: tool is not in this run's capability grant",
        DenyReason::CapabilityQuotaExhausted => "error: capability quota exhausted for this tool",
    }
}
