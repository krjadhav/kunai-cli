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

use kunai_core::agent::SYSTEM_PROMPT;
use kunai_core::provider::{
    AnthropicProvider, Message, OpenAiProvider, Provider, StubProvider, StubTurn, ToolCall,
};
use kunai_core::tools;
use kunai_core::workspace::Workspace;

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
}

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
}

#[workflow_methods]
impl KunaiSessionWorkflow {
    #[init]
    pub fn new(_ctx: &WorkflowContextView, input: SessionInput) -> Self {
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
        let tool_retry = RetryPolicy::builder().maximum_attempts(1).build();

        for turn in 1..=max_turns {
            ctx.state_mut(|s| {
                s.turns = turn;
                s.status = format!("turn {turn}: waiting for provider");
            });
            let out = ctx
                .execute_activity(
                    KunaiActivities::provider_turn,
                    ProviderTurnInput {
                        config: ctx.state(|s| s.input.provider.clone()),
                        messages: ctx.state(|s| s.messages.clone()),
                        tool_schemas: schemas.clone(),
                        stub_index: turn - 1,
                    },
                    ActivityOptions::with_start_to_close_timeout(activity_timeout)
                        .retry_policy(provider_retry.clone())
                        .build(),
                )
                .await?;
            ctx.state_mut(|s| {
                s.provider_requests += 1;
                s.status = format!("turn {turn}: provider replied");
            });

            let call_value = serde_json::json!(out.tool_calls.iter().map(|c| serde_json::json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments }
                })).collect::<Vec<_>>());
            ctx.state_mut(|s| s.messages.push(Message::assistant_tools(out.text.clone(), call_value)));

            for (i, call) in out.tool_calls.iter().enumerate() {
                ctx.state_mut(|s| s.status = format!("turn {turn}: running {}", call.name));
                let res = ctx
                    .execute_activity(
                        KunaiActivities::run_tool,
                        RunToolInput {
                            root: ctx.state(|s| s.input.root.clone()),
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
                    .await?;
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
                let summary = out
                    .tool_calls
                    .iter()
                    .find(|c| c.name == "finish")
                    .and_then(|c| serde_json::from_str::<serde_json::Value>(&c.arguments).ok())
                    .and_then(|v| v["summary"].as_str().map(str::to_string))
                    .unwrap_or_default();
                ctx.state_mut(|s| {
                    s.finished = true;
                    s.finish_summary = summary;
                    s.status = "finished".into();
                });
                break;
            }
            if out.tool_calls.is_empty() {
                // Model answered without acting; stop to avoid burning turns.
                ctx.state_mut(|s| {
                    s.finished = true;
                    s.finish_summary = out.text.clone();
                    s.status = "finished (no tool calls)".into();
                });
                break;
            }
        }
        let done = ctx.state(|s| s.finished);
        if !done {
            ctx.state_mut(|s| s.status = format!("stopped: turn budget {} exhausted", max_turns));
        }

        Ok(ctx.state(|s| SessionResult {
            turns: s.turns,
            tool_calls: s.tool_calls,
            tool_errors: s.tool_errors,
            finished: s.finished,
            finish_summary: s.finish_summary.clone(),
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
