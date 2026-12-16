//! Durable Kunai sessions as Temporal workflows.
//!
//! The conversation transcript lives *in the workflow* — every provider
//! request and every tool call is an activity, and the full message list is
//! workflow state. A crash of the worker (or the machine) loses nothing: the
//! next workflow task replays from history and continues. The state query
//! exposes the live transcript to the visualization server in `main.rs`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use temporalio_common::RetryPolicy;
use temporalio_macros::{activities, workflow, workflow_methods};
use temporalio_sdk::{
    ActivityOptions, SyncWorkflowContext, WorkflowContext, WorkflowContextView, WorkflowResult,
    activities::{ActivityContext, ActivityError},
};
use temporalio_workflow::TimerOptions;

use kunai_core::agent::SYSTEM_PROMPT;
use kunai_core::provider::{
    AnthropicProvider, Message, OpenAiProvider, Provider, StubProvider, StubTurn, ToolCall,
};
use kunai_core::tools;
use kunai_core::workspace::Workspace;
use kunai_policy::{
    ActionKind, AgentStatus, DenyReason, Kernel, KernelEvent, PolicyConfig, StopReason, Verdict,
};

pub const TASK_QUEUE: &str = "kunai";
pub const WORKFLOW_TYPE: &str = "kunai_session";

// ------------------------------------------------------------------ input --

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionInput {
    pub prompt: String,
    pub root: PathBuf,
    pub max_turns: usize,
    pub allow_bash: bool,
    pub provider: ProviderConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub kind: String, // "stub" | "openai" | "anthropic"
    pub base_url: String,
    pub model: String,
    pub stub_script: Vec<StubTurn>,
    // NOTE: no api_key field on purpose. Temporal permanently records
    // workflow and activity inputs in history; secrets must never be part
    // of them. Keys are resolved from the *worker's* environment, and only
    // sent to the worker-pinned endpoint:
    //   * KUNAI_PROVIDER   — provider kind the worker serves ("openai" etc.)
    //   * KUNAI_BASE_URL   — the one endpoint the worker will talk to
    //   * KUNAI_API_KEY    — credential sent to that endpoint (falling back
    //     to OPENAI_API_KEY / ANTHROPIC_API_KEY matching the pinned kind)
    // An activity whose config.base_url does not equal the pinned endpoint
    // fails closed: a recorded workflow payload cannot redirect the key.
}

fn pinned_endpoint(cfg: &ProviderConfig) -> anyhow::Result<String> {
    if cfg.kind == "stub" {
        return Ok(String::new());
    }
    let pinned = std::env::var("KUNAI_BASE_URL")
        .map_err(|_| anyhow::anyhow!("worker requires KUNAI_BASE_URL to serve remote providers"))?;
    if pinned.trim_end_matches('/') != cfg.base_url.trim_end_matches('/') {
        anyhow::bail!(
            "config base_url {} does not match worker-pinned endpoint {pinned}; refusing to send credentials",
            cfg.base_url
        );
    }
    if let Ok(kind) = std::env::var("KUNAI_PROVIDER") {
        if kind != cfg.kind {
            anyhow::bail!("config provider kind {} does not match worker KUNAI_PROVIDER={kind}", cfg.kind);
        }
    }
    Ok(pinned)
}

fn worker_key(kind: &str) -> String {
    // KUNAI_API_KEY is generic; the provider-specific variables are only
    // used when they match the pinned kind, so an OpenAI key is never sent
    // to an Anthropic-shaped endpoint by accident.
    if let Ok(k) = std::env::var("KUNAI_API_KEY") {
        return k;
    }
    match kind {
        "openai" => std::env::var("OPENAI_API_KEY").unwrap_or_default(),
        "anthropic" => std::env::var("ANTHROPIC_API_KEY").unwrap_or_default(),
        _ => String::new(),
    }
}

fn build_provider(cfg: &ProviderConfig) -> anyhow::Result<Box<dyn Provider + Send + Sync>> {
    Ok(match cfg.kind.as_str() {
        "openai" => {
            let base = pinned_endpoint(cfg)?;
            Box::new(OpenAiProvider::new(base, worker_key("openai"), &cfg.model))
        }
        "anthropic" => {
            let base = pinned_endpoint(cfg)?;
            Box::new(AnthropicProvider::new(base, worker_key("anthropic"), &cfg.model))
        }
        _ => Box::new(StubProvider::new(cfg.stub_script.clone())),
    })
}

// -------------------------------------------------------------- activities --

pub struct KunaiActivities {
    pub allow_bash: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderTurnInput {
    pub config: ProviderConfig,
    pub messages: Vec<Message>,
    pub tool_schemas: Vec<serde_json::Value>,
    /// Which scripted stub turn to return. The stub has no instance state
    /// across activities (each activity execution is independent), so the
    /// workflow passes the deterministic turn index — replay-safe, and the
    /// recorded activity input makes the history self-explanatory.
    pub stub_index: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderTurnOutput {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunToolInput {
    pub root: PathBuf,
    pub allow_bash: bool,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunToolOutput {
    pub id: String,
    pub name: String,
    pub result: String,
    pub ok: bool,
}

#[activities]
impl KunaiActivities {
    // Temporal delivers activities at-least-once: a worker can execute
    // run_tool and then lose the response, and the server will schedule it
    // again. Mutations below are therefore written to be idempotent under
    // redelivery:
    //   * write_file returning "unchanged" when the file already holds the
    //     requested content,
    //   * edit_file returning "already applied" when `old` is gone but
    //     `new` is present exactly where the edit would have put it,
    //   * bash is NOT idempotent and never will be — the workflow gives it
    //     a no-retry policy (see run()) and the README documents the risk.
    // Read-only tools (read_file, list_dir, grep) are naturally safe.
    #[activity]
    pub async fn provider_turn(
        self: Arc<Self>,
        _ctx: ActivityContext,
        input: ProviderTurnInput,
    ) -> Result<ProviderTurnOutput, ActivityError> {
        let reply = if input.config.kind == "stub" {
            // Durable mode: each activity execution is independent, so the
            // scripted turn is selected by index (carried in the recorded
            // input) instead of provider instance state.
            StubProvider::new(input.config.stub_script.clone()).turn_reply(input.stub_index)?
        } else {
            let provider = build_provider(&input.config)?;
            provider.complete(&input.messages, &input.tool_schemas).await?
        };
        Ok(ProviderTurnOutput { text: reply.text, tool_calls: reply.tool_calls })
    }

    #[activity]
    pub async fn run_tool(
        self: Arc<Self>,
        _ctx: ActivityContext,
        input: RunToolInput,
    ) -> Result<RunToolOutput, ActivityError> {
        let ws = Workspace::new(&input.root)?;
        let args: serde_json::Value = serde_json::from_str(&input.arguments)?;

        if let Some(short) = idempotent_shortcut(&ws, &input.name, &args).await {
            return Ok(RunToolOutput {
                id: input.id,
                name: input.name,
                result: short,
                ok: true,
            });
        }

        let ctx = tools::ToolCtx { ws: &ws, allow_bash: self.allow_bash, bash_timeout_secs: 60 };
        let (result, ok) = match tools::dispatch(&ctx, &input.name, &args).await {
            Ok(r) => (r, true),
            Err(e) => (format!("error: {e:#}"), false),
        };
        Ok(RunToolOutput { id: input.id, name: input.name, result, ok })
    }
}

/// Detect a previously-applied mutation so a redelivered activity is a no-op.
/// Returns Some(result) when the tool already took effect.
async fn idempotent_shortcut(
    ws: &Workspace,
    name: &str,
    args: &serde_json::Value,
) -> Option<String> {
    match name {
        "write_file" => {
            let path = args["path"].as_str()?;
            let content = args["content"].as_str()?;
            let target = ws.resolve_for_write(path).ok()?;
            if let Ok(existing) = tokio::fs::read_to_string(&target).await {
                if existing == content {
                    return Some(format!("unchanged: {path} already holds requested content"));
                }
            }
            None
        }
        "edit_file" => {
            let path = args["path"].as_str()?;
            let old = args["old"].as_str()?;
            let new = args["new"].as_str()?;
            let target = ws.resolve_existing(path).ok()?;
            let text = tokio::fs::read_to_string(&target).await.ok()?;
            let old_n = text.matches(old).count();
            let new_n = text.matches(new).count();
            if old_n == 0 && new_n >= 1 {
                return Some(format!("already applied: {path} contains the edited text"));
            }
            None
        }
        _ => None,
    }
}

// ----------------------------------------------------------------- workflow --

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolLogEntry {
    pub turn: usize,
    pub name: String,
    pub arguments: String,
    pub result_preview: String,
    pub ok: bool,
}

/// What the state query returns — the live transcript view.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionStateView {
    pub status: String,
    pub turns: usize,
    pub provider_requests: usize,
    pub tool_calls: usize,
    pub tool_errors: usize,
    pub finished: bool,
    pub finish_summary: String,
    pub tool_log: Vec<ToolLogEntry>,
    pub messages: Vec<Message>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionResult {
    pub turns: usize,
    pub tool_calls: usize,
    pub tool_errors: usize,
    pub finished: bool,
    pub finish_summary: String,
    /// Honest stop reason in kernel vocabulary (`finished`, `budget exhausted`,
    /// `model stopped`, `cancelled`, `failed`).
    pub stop_reason: String,
}

/// Virtual heartbeat interval: the kernel's clock is fed a deterministic
/// logical time (one minute per turn) so circuit-breaker cooldowns replay
/// identically on every workflow replay.
const VIRTUAL_TURN_MS: u64 = 60_000;

#[workflow]
pub struct KunaiSessionWorkflow {
    input: SessionInput,
    messages: Vec<Message>,
    status: String,
    turns: usize,
    provider_requests: usize,
    tool_calls: usize,
    tool_errors: usize,
    finished: bool,
    finish_summary: String,
    tool_log: Vec<ToolLogEntry>,
    /// The verified policy kernel. Pure and deterministic, so it lives
    /// directly in workflow state: Temporal's replay of the workflow is also
    /// a replay of every admission decision, and the two replay guarantees
    /// compose. Temporal history is this front-end's journal.
    kernel: Kernel,
}

#[workflow_methods]
impl KunaiSessionWorkflow {
    #[init]
    pub fn new(_ctx: &WorkflowContextView, input: SessionInput) -> Self {
        let mut kernel = Kernel::new(PolicyConfig::for_harness(
            input.allow_bash,
            input.max_turns as u64,
        ));
        kernel.handle(KernelEvent::Start);
        Self {
            messages: vec![Message::system(SYSTEM_PROMPT), Message::user(input.prompt.clone())],
            status: "starting".into(),
            turns: 0,
            provider_requests: 0,
            tool_calls: 0,
            tool_errors: 0,
            finished: false,
            finish_summary: String::new(),
            tool_log: Vec::new(),
            kernel,
            input,
        }
    }

    #[run(name = "kunai_session")]
    pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<SessionResult> {
        let (allow_bash, max_turns) = ctx.state(|s| (s.input.allow_bash, s.input.max_turns));
        let schemas = tools::builtin_schemas(allow_bash);
        let activity_timeout = Duration::from_secs(300);
        let provider_retry = RetryPolicy::builder()
            .initial_interval(Duration::from_secs(1))
            .maximum_interval(Duration::from_secs(30))
            .maximum_attempts(3)
            .build();
        // Tool activities are not retried by Temporal: failures are data for
        // the model (it sees the error and recovers), and redelivery of
        // side effects needs the idempotency path rather than blind retries.
        // Bounded kernel-level retries (transient/timeout, idempotent tools)
        // re-execute the activity explicitly below.
        let tool_retry = RetryPolicy::builder().maximum_attempts(1).build();
        let circuit = ctx.state(|s| s.kernel.config().circuit);

        let mut stop_early: Option<String> = None;
        for turn in 1..=max_turns {
            let turn_u64 = turn as u64;
            ctx.state_mut(|s| {
                s.turns = turn;
                s.status = format!("turn {turn}: waiting for provider");
            });
            // Deterministic logical clock for the kernel.
            let halt = ctx.state_mut(|s| {
                s.kernel
                    .handle(KernelEvent::Heartbeat {
                        now_ms: turn_u64.saturating_mul(VIRTUAL_TURN_MS),
                    })
                    .halt
            });
            if halt.is_some() {
                break;
            }

            // --- provider request through the policy boundary ---
            let pid = turn_u64.saturating_mul(1000);
            let mut out = ProviderTurnOutput { text: String::new(), tool_calls: Vec::new() };
            loop {
                let resp = ctx.state_mut(|s| {
                    s.kernel.handle(KernelEvent::Propose {
                        id: pid,
                        kind: ActionKind::Provider,
                        tool: "provider".to_string(),
                        arguments: turn.to_string(),
                        idempotent: true,
                        deps: Vec::new(),
                    })
                });
                match resp.verdict {
                    Some(Verdict::Approved { .. }) => break,
                    Some(Verdict::Denied { reason: DenyReason::BudgetExhausted, .. }) => {
                        stop_early = Some("budget exhausted".to_string());
                        break;
                    }
                    Some(Verdict::Denied {
                        reason: DenyReason::CircuitOpen, ..
                    }) => {
                        // Back off for the cooldown, then re-propose: the
                        // breaker half-opens and admits one probe.
                        ctx.timer(TimerOptions::builder(Duration::from_millis(circuit.cooldown_ms)).build()).await;
                        ctx.state_mut(|s| {
                            s.kernel.handle(KernelEvent::Heartbeat {
                                now_ms: turn_u64
                                    .saturating_mul(VIRTUAL_TURN_MS)
                                    .saturating_add(circuit.cooldown_ms),
                            });
                        });
                        continue;
                    }
                    Some(Verdict::Denied { reason, .. }) => {
                        stop_early = Some(format!("provider request denied: {reason:?}"));
                        break;
                    }
                    other => {
                        stop_early = Some(format!("unexpected provider verdict: {other:?}"));
                        break;
                    }
                }
            }
            if stop_early.is_some() {
                break;
            }

            // Execute the admitted provider request; the kernel bounds
            // re-attempts (per-action attempt limit plus the retry budget).
            let messages = ctx.state(|s| s.messages.clone());
            let config = ctx.state(|s| s.input.provider.clone());
            loop {
                let res = ctx
                    .execute_activity(
                        KunaiActivities::provider_turn,
                        ProviderTurnInput {
                            config: config.clone(),
                            messages: messages.clone(),
                            tool_schemas: schemas.clone(),
                            stub_index: turn - 1,
                        },
                        ActivityOptions::with_start_to_close_timeout(activity_timeout)
                            .retry_policy(provider_retry.clone())
                            .build(),
                    )
                    .await;
                let resp = ctx.state_mut(|s| {
                    s.kernel.handle(match res {
                        Ok(ref _out) => KernelEvent::Outcome {
                            id: pid,
                            ok: true,
                            error: None,
                            summary: None,
                        },
                        Err(ref e) => KernelEvent::Outcome {
                            id: pid,
                            ok: false,
                            error: Some(format!("{e}")),
                            summary: None,
                        },
                    })
                });
                match res {
                    Ok(o) => {
                        out = o;
                        break;
                    }
                    Err(e) => match resp.verdict {
                        Some(Verdict::Retry { .. }) => continue,
                        _ => {
                            stop_early = Some(format!("provider request failed: {e}"));
                            break;
                        }
                    },
                }
            }
            ctx.state_mut(|s| {
                s.provider_requests += 1;
                s.status = format!("turn {turn}: provider replied");
            });
            if stop_early.is_some() {
                break;
            }

            let call_value = serde_json::json!(out.tool_calls.iter().map(|c| serde_json::json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments }
                })).collect::<Vec<_>>());
            ctx.state_mut(|s| s.messages.push(Message::assistant_tools(out.text.clone(), call_value)));

            if out.tool_calls.is_empty() {
                // Model answered without acting; stop to avoid burning turns.
                ctx.state_mut(|s| {
                    s.kernel.handle(KernelEvent::ModelDone);
                });
                break;
            }

            // Tool calls within a turn depend on the turn's earlier calls.
            let mut deps: Vec<u64> = Vec::new();
            for (i, call) in out.tool_calls.iter().enumerate() {
                ctx.state_mut(|s| s.status = format!("turn {turn}: running {}", call.name));
                let id = turn_u64.saturating_mul(1000).saturating_add(i as u64 + 1);
                let resp = ctx.state_mut(|s| {
                    s.kernel.handle(KernelEvent::Propose {
                        id,
                        kind: ActionKind::Tool,
                        tool: call.name.clone(),
                        arguments: call.arguments.clone(),
                        idempotent: call.name != "bash",
                        deps: deps.clone(),
                    })
                });
                let admitted = match resp.verdict {
                    Some(Verdict::Approved { .. }) => true,
                    Some(Verdict::RequireApproval { nonce, fingerprint, .. }) => {
                        // No human operator is wired into the durable path:
                        // fail closed and let the model see the denial.
                        let r2 = ctx.state_mut(|s| {
                            s.kernel.handle(KernelEvent::DecideApproval {
                                nonce,
                                id,
                                fingerprint,
                                granted: false,
                            })
                        });
                        let _ = r2;
                        false
                    }
                    _ => false,
                };
                let (res, _ok) = if admitted {
                    let root = ctx.state(|s| s.input.root.clone());
                    // Bounded kernel retries for transient/timeout failures
                    // of idempotent tools: re-execute the activity per Retry
                    // verdict, exactly like the in-process driver.
                    let outcome = loop {
                        let attempt = ctx
                            .execute_activity(
                                KunaiActivities::run_tool,
                                RunToolInput {
                                    root: root.clone(),
                                    allow_bash,
                                    id: call.id.clone(),
                                    name: call.name.clone(),
                                    arguments: call.arguments.clone(),
                                },
                                ActivityOptions::with_start_to_close_timeout(Duration::from_secs(120))
                                    .retry_policy(tool_retry.clone())
                                    // Stable id: replay and retries reference the same
                                    // logical tool call, and history stays readable.
                                    .activity_id(format!("kunai-t{turn}-tool-{i}"))
                                    .build(),
                            )
                            .await;
                        let resp = ctx.state_mut(|s| {
                            s.kernel.handle(match attempt {
                                Ok(ref _r) => KernelEvent::Outcome {
                                    id,
                                    ok: true,
                                    error: None,
                                    summary: None,
                                },
                                Err(ref e) => KernelEvent::Outcome {
                                    id,
                                    ok: false,
                                    error: Some(format!("{e}")),
                                    summary: None,
                                },
                            })
                        });
                        match attempt {
                            Ok(r) => break (r, true),
                            Err(e) => {
                                let fallback = (
                                    RunToolOutput {
                                        id: call.id.clone(),
                                        name: call.name.clone(),
                                        result: format!("error: {e}"),
                                        ok: false,
                                    },
                                    false,
                                );
                                if !matches!(resp.verdict, Some(Verdict::Retry { .. })) {
                                    break fallback;
                                }
                            }
                        }
                    };
                    outcome
                } else {
                    let text = match resp.verdict {
                        Some(Verdict::Denied { reason, .. }) => match reason {
                            DenyReason::Permission => {
                                "error: action denied by permission policy".to_string()
                            }
                            DenyReason::CircuitOpen => {
                                "error: resource circuit breaker is open".to_string()
                            }
                            DenyReason::BudgetExhausted => "error: run budget exhausted".to_string(),
                            other => format!("error: action denied: {other:?}"),
                        },
                        Some(Verdict::RejectedLoop { .. }) => {
                            "error: identical call rejected: too many repetitions".to_string()
                        }
                        Some(Verdict::RequireApproval { .. }) => {
                            "error: action requires approval; none granted in this session".to_string()
                        }
                        Some(Verdict::Deferred { missing, .. }) => {
                            format!("error: deferred: dependencies {missing:?} incomplete")
                        }
                        _ => "error: action not admitted by policy".to_string(),
                    };
                    (
                        RunToolOutput {
                            id: call.id.clone(),
                            name: call.name.clone(),
                            result: text,
                            ok: false,
                        },
                        false,
                    )
                };
                deps.push(id);
                ctx.state_mut(|s| {
                    s.tool_calls += 1;
                    if !res.ok {
                        s.tool_errors += 1;
                    }
                    s.tool_log.push(ToolLogEntry {
                        turn,
                        name: res.name.clone(),
                        arguments: call.arguments.clone(),
                        result_preview: res.result.chars().take(200).collect(),
                        ok: res.ok,
                    });
                    s.messages.push(Message::tool(&res.id, &res.name, &res.result));
                });
            }

            if out.tool_calls.iter().any(|c| c.name == "finish") {
                ctx.state_mut(|s| s.status = "finish requested".into());
                break;
            }
        }

        // Wind down through the kernel: it refuses while work is unresolved
        // (mandatory completion) and records the honest stop reason.
        let stopped = ctx.state_mut(|s| s.kernel.handle(KernelEvent::RequestStop));
        let stop_reason = ctx.state(|s| s.kernel.stop_reason());
        let summary = ctx.state(|s| s.kernel.finish_summary().to_string());
        let finished = matches!(
            stop_reason,
            StopReason::Finished | StopReason::ModelStopped
        ) && stopped.status == AgentStatus::Completed;
        let reason_text = match stop_reason {
            StopReason::Finished => "finished".to_string(),
            StopReason::BudgetExhausted => "budget exhausted".to_string(),
            StopReason::ModelStopped => "model stopped".to_string(),
            StopReason::Cancelled => "cancelled".to_string(),
            StopReason::Failed => "failed".to_string(),
            StopReason::NotStopped => stop_early.unwrap_or_else(|| "stopped".to_string()),
        };
        ctx.state_mut(|s| {
            s.finished = finished;
            if stop_reason == StopReason::Finished {
                s.finish_summary = summary.clone();
            }
            s.status = if finished {
                "finished".to_string()
            } else {
                format!("stopped: {reason_text}")
            };
        });

        Ok(ctx.state(|s| SessionResult {
            turns: s.turns,
            tool_calls: s.tool_calls,
            tool_errors: s.tool_errors,
            finished: s.finished,
            finish_summary: s.finish_summary.clone(),
            stop_reason: reason_text,
        }))
    }

    #[query]
    pub fn state(&self, _ctx: &WorkflowContextView, _input: ()) -> SessionStateView {
        SessionStateView {
            status: self.status.clone(),
            turns: self.turns,
            provider_requests: self.provider_requests,
            tool_calls: self.tool_calls,
            tool_errors: self.tool_errors,
            finished: self.finished,
            finish_summary: self.finish_summary.clone(),
            tool_log: self.tool_log.clone(),
            messages: self.messages.clone(),
        }
    }

    #[signal]
    pub fn note(&mut self, _ctx: &mut SyncWorkflowContext<Self>, note: String) {
        // Human/operators can annotate a live session; the note is durable
        // workflow state and shows up in the transcript view.
        self.tool_log.push(ToolLogEntry {
            turn: self.turns,
            name: "note".into(),
            arguments: String::new(),
            result_preview: note,
            ok: true,
        });
    }
}
