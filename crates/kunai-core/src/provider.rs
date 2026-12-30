//! Model provider abstraction.
//!
//! One `Provider` trait, three implementations:
//! - [`OpenAiProvider`] — Chat Completions API, works against local servers
//!   (llama.cpp, vLLM, Ollama, LiteLLM) and remote OpenAI-compatible APIs.
//! - [`AnthropicProvider`] — Messages API, works against Anthropic or any
//!   Anthropic-compatible endpoint via `base_url`.
//! - [`StubProvider`] — deterministic scripted provider for tests, demos,
//!   benchmarks, and offline verification. Never touches the network.
//!
//! All providers retry transient failures (network errors, 429, 5xx) with
//! exponential backoff, so an unattended loop survives flaky endpoints.

use std::borrow::Cow;
use std::sync::Mutex;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};

/// A message in the provider-neutral conversation transcript.
///
/// `tool_call_id`/`tool_calls` mirror the OpenAI shape; the Anthropic
/// provider converts them to `tool_result`/`tool_use` blocks.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
}

impl Message {
    pub fn system(text: impl Into<String>) -> Self {
        Self { role: "system".into(), content: text.into(), tool_call_id: None, tool_calls: None }
    }
    pub fn user(text: impl Into<String>) -> Self {
        Self { role: "user".into(), content: text.into(), tool_call_id: None, tool_calls: None }
    }
    pub fn assistant(text: impl Into<String>) -> Self {
        Self { role: "assistant".into(), content: text.into(), tool_call_id: None, tool_calls: None }
    }
    pub fn assistant_tools(text: impl Into<String>, tool_calls: Value) -> Self {
        Self { role: "assistant".into(), content: text.into(), tool_call_id: None, tool_calls: Some(tool_calls) }
    }
    pub fn tool(id: &str, name: &str, result: &str) -> Self {
        // Providers see the tool name in `content`; the id links the result.
        let _ = name;
        Self {
            role: "tool".into(),
            content: result.into(),
            tool_call_id: Some(id.into()),
            tool_calls: None,
        }
    }
}

/// A tool call the model requested.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Arguments as a raw JSON string (models sometimes emit invalid JSON;
    /// the agent loop handles that gracefully).
    pub arguments: String,
}

/// The model's reply: optional text plus zero or more tool calls.
#[derive(Debug, Clone, Default)]
pub struct Reply {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    /// Provider-reported usage, when available (prompt/completion chars as
    /// reported; exact fields vary by provider).
    pub usage: Option<Value>,
}

#[async_trait]
pub trait Provider: Send + Sync {
    fn name(&self) -> &str;
    fn model(&self) -> &str;
    async fn complete(&self, messages: &[Message], tools: &[Value]) -> Result<Reply>;
}

enum Attempt {
    Done(Reply),
    Retry(anyhow::Error),
    Fatal(anyhow::Error),
}

async fn with_retries<F, Fut>(attempts: u32, f: F) -> Result<Reply>
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Attempt>,
{
    let mut delay = Duration::from_millis(500);
    let mut last: Option<anyhow::Error> = None;
    for i in 0..attempts {
        match f().await {
            Attempt::Done(r) => return Ok(r),
            Attempt::Fatal(e) => return Err(e),
            Attempt::Retry(e) => {
                last = Some(e);
                if i + 1 < attempts {
                    tokio::time::sleep(delay).await;
                    delay *= 2;
                }
            }
        }
    }
    Err(last.expect("at least one attempt"))
}

// ------------------------------------------------------- request bodies --
//
// Every provider call re-sends the whole conversation history, so building
// the request body is O(history) per turn. These builders serialize
// borrowed views of the history exactly once. The previous construction
// (`json!({ "messages": messages, .. })`, `anthropic_messages`) first
// deep-cloned every message string into a `serde_json::Value` tree and
// then serialized that tree again in reqwest — two full passes over the
// history plus one allocation per string field, per call. Wire format is
// unchanged (see `request_bodies_match_legacy_wire_format` test and
// `tests/context_cost.rs` bench).

#[derive(serde::Serialize)]
struct OpenAiRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    tools: &'a [Value],
    tool_choice: &'a str,
}

/// Serialize an OpenAI Chat Completions request body without cloning the
/// history into an intermediate `Value` tree.
pub fn openai_request_body(model: &str, messages: &[Message], tools: &[Value]) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(&OpenAiRequest {
        model,
        messages,
        tools,
        tool_choice: "auto",
    })?)
}

#[derive(serde::Serialize)]
struct AnthropicRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    system: Cow<'a, str>,
    messages: Vec<AnthropicMessage<'a>>,
    tools: Vec<AnthropicTool<'a>>,
}

#[derive(serde::Serialize)]
struct AnthropicMessage<'a> {
    role: &'a str,
    content: AnthropicContent<'a>,
}

#[derive(serde::Serialize)]
#[serde(untagged)]
enum AnthropicContent<'a> {
    Text(&'a str),
    Blocks(Vec<AnthropicBlock<'a>>),
}

#[derive(serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicBlock<'a> {
    Text { text: &'a str },
    ToolResult { tool_use_id: &'a Option<String>, content: &'a str },
    ToolUse { id: &'a Value, name: &'a Value, input: Value },
}

#[derive(serde::Serialize)]
struct AnthropicTool<'a> {
    name: &'a Value,
    description: &'a Value,
    input_schema: &'a Value,
}

/// Serialize an Anthropic Messages request body without cloning the
/// history into an intermediate `Value` tree. Same conversion as
/// [`anthropic_messages`] (system extracted, tool results/calls as
/// blocks), but content strings are borrowed; only each tool call's
/// `input` object is materialised, as before, because the API wants the
/// arguments as JSON rather than a string.
pub fn anthropic_request_body(
    model: &str,
    messages: &[Message],
    tools: &[Value],
) -> Result<Vec<u8>> {
    let systems: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .collect();
    let system: Cow<'_, str> = match systems.as_slice() {
        [] => Cow::Borrowed(""),
        [only] => Cow::Borrowed(only),
        many => Cow::Owned(many.join("\n")),
    };
    let messages: Vec<AnthropicMessage<'_>> = messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| match m.role.as_str() {
            "tool" => AnthropicMessage {
                role: "user",
                content: AnthropicContent::Blocks(vec![AnthropicBlock::ToolResult {
                    tool_use_id: &m.tool_call_id,
                    content: &m.content,
                }]),
            },
            "assistant" => {
                let mut blocks = Vec::new();
                if !m.content.is_empty() {
                    blocks.push(AnthropicBlock::Text { text: &m.content });
                }
                if let Some(calls) = m.tool_calls.as_ref().and_then(Value::as_array) {
                    for c in calls {
                        let input: Value =
                            serde_json::from_str(c["function"]["arguments"].as_str().unwrap_or("{}"))
                                .unwrap_or_else(|_| json!({}));
                        blocks.push(AnthropicBlock::ToolUse {
                            id: &c["id"],
                            name: &c["function"]["name"],
                            input,
                        });
                    }
                }
                AnthropicMessage { role: "assistant", content: AnthropicContent::Blocks(blocks) }
            }
            role => AnthropicMessage { role, content: AnthropicContent::Text(&m.content) },
        })
        .collect();
    let tools: Vec<AnthropicTool<'_>> = tools
        .iter()
        .map(|t| AnthropicTool {
            name: &t["function"]["name"],
            description: &t["function"]["description"],
            input_schema: &t["function"]["parameters"],
        })
        .collect();
    Ok(serde_json::to_vec(&AnthropicRequest {
        model,
        max_tokens: 8192,
        system,
        messages,
        tools,
    })?)
}

// ---------------------------------------------------------------- OpenAI --

pub struct OpenAiProvider {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub client: reqwest::Client,
}

impl OpenAiProvider {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            model: model.into(),
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(300))
                .build()
                .expect("reqwest client"),
        }
    }
}

#[async_trait]
impl Provider for OpenAiProvider {
    fn name(&self) -> &str {
        "openai"
    }
    fn model(&self) -> &str {
        &self.model
    }

    async fn complete(&self, messages: &[Message], tools: &[Value]) -> Result<Reply> {
        let body = openai_request_body(&self.model, messages, tools)?;
        if std::env::var_os("KUNAI_DEBUG").is_some() {
            eprintln!("[kunai debug] openai request: {}", String::from_utf8_lossy(&body));
        }
        with_retries(4, || async {
            let resp = match self
                .client
                .post(format!("{}/chat/completions", self.base_url))
                .bearer_auth(&self.api_key)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.clone())
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => return Attempt::Retry(anyhow::anyhow!("openai: request failed: {e}")),
            };
            let status = resp.status();
            if status.is_client_error() && status != reqwest::StatusCode::TOO_MANY_REQUESTS {
                let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                return Attempt::Fatal(anyhow::anyhow!("openai: HTTP {status}: {val}"));
            }
            let val: Value = match resp.json().await {
                Ok(v) => v,
                Err(e) => return Attempt::Retry(anyhow::anyhow!("openai: invalid JSON: {e}")),
            };
            if !status.is_success() {
                return Attempt::Retry(anyhow::anyhow!("openai: HTTP {status}: {val}"));
            }
            let choice = val["choices"][0].clone();
            let msg = &choice["message"];
            let mut reply = Reply::default();
            // Some local servers populate reasoning fields instead of content.
            reply.text = msg["content"]
                .as_str()
                .map(str::to_string)
                .filter(|s| !s.is_empty())
                .or_else(|| msg["reasoning_content"].as_str().map(str::to_string))
                .or_else(|| msg["reasoning"].as_str().map(str::to_string))
                .unwrap_or_default();
            if let Some(calls) = choice["message"]["tool_calls"].as_array() {
                for c in calls {
                    let args = &c["function"]["arguments"];
                    reply.tool_calls.push(ToolCall {
                        id: c["id"].as_str().unwrap_or_default().to_string(),
                        name: c["function"]["name"].as_str().unwrap_or_default().to_string(),
                        // OpenAI: string holding JSON. Some local servers
                        // (e.g. Ollama) already decode it to an object.
                        arguments: match args {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        },
                    });
                }
            }
            reply.usage = val.get("usage").cloned();
            Attempt::Done(reply)
        })
        .await
    }
}

// ------------------------------------------------------------- Anthropic --

/// Convert provider-neutral messages to Anthropic's shape: system extracted
/// by the caller, tool results as `tool_result` blocks, assistant tool calls
/// as `tool_use` blocks. Pure so it can be unit-tested without a server.
pub fn anthropic_messages(messages: &[Message]) -> Vec<Value> {
    messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| match m.role.as_str() {
            "tool" => json!({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                }]
            }),
            "assistant" => {
                let mut blocks = Vec::new();
                if !m.content.is_empty() {
                    blocks.push(json!({ "type": "text", "text": m.content }));
                }
                if let Some(calls) = &m.tool_calls {
                    for c in calls.as_array().cloned().unwrap_or_default() {
                        let input: Value =
                            serde_json::from_str(c["function"]["arguments"].as_str().unwrap_or("{}"))
                                .unwrap_or_else(|_| json!({}));
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": c["id"],
                            "name": c["function"]["name"],
                            "input": input,
                        }));
                    }
                }
                json!({ "role": "assistant", "content": blocks })
            }
            role => json!({ "role": role, "content": m.content }),
        })
        .collect()
}

pub struct AnthropicProvider {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub client: reqwest::Client,
}

impl AnthropicProvider {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            model: model.into(),
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(300))
                .build()
                .expect("reqwest client"),
        }
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        "anthropic"
    }
    fn model(&self) -> &str {
        &self.model
    }

    async fn complete(&self, messages: &[Message], tools: &[Value]) -> Result<Reply> {
        let body = anthropic_request_body(&self.model, messages, tools)?;
        with_retries(4, || async {
            let resp = match self
                .client
                .post(format!("{}/v1/messages", self.base_url))
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01")
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.clone())
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => return Attempt::Retry(anyhow::anyhow!("anthropic: request failed: {e}")),
            };
            let status = resp.status();
            if status.is_client_error() && status != reqwest::StatusCode::TOO_MANY_REQUESTS {
                let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                return Attempt::Fatal(anyhow::anyhow!("anthropic: HTTP {status}: {val}"));
            }
            let val: Value = match resp.json().await {
                Ok(v) => v,
                Err(e) => return Attempt::Retry(anyhow::anyhow!("anthropic: invalid JSON: {e}")),
            };
            if !status.is_success() {
                return Attempt::Retry(anyhow::anyhow!("anthropic: HTTP {status}: {val}"));
            }
            let mut reply = Reply::default();
            for block in val["content"].as_array().cloned().unwrap_or_default() {
                match block["type"].as_str().unwrap_or("") {
                    "text" => {
                        reply.text.push_str(block["text"].as_str().unwrap_or_default());
                        reply.text.push('\n');
                    }
                    "tool_use" => {
                        reply.tool_calls.push(ToolCall {
                            id: block["id"].as_str().unwrap_or_default().to_string(),
                            name: block["name"].as_str().unwrap_or_default().to_string(),
                            arguments: block["input"].to_string(),
                        });
                    }
                    _ => {}
                }
            }
            reply.usage = val.get("usage").cloned();
            Attempt::Done(reply)
        })
        .await
    }
}

// ------------------------------------------------------------------ Stub --

/// A pre-programmed turn: fixed text plus tool calls (or a pending error).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum StubTurn {
    Reply { text: String, tool_calls: Vec<(String, String)> },
    Fail(String),
}

/// Deterministic provider. Each `complete` pops the next scripted turn.
/// If the script runs out, the provider emits `finish` with a summary.
pub struct StubProvider {
    pub model: String,
    script: Mutex<std::collections::VecDeque<StubTurn>>,
    pub calls: Mutex<usize>,
}

impl StubProvider {
    pub fn new(script: Vec<StubTurn>) -> Self {
        Self {
            model: "stub".into(),
            script: Mutex::new(script.into()),
            calls: Mutex::new(0),
        }
    }

    pub fn request_count(&self) -> usize {
        *self.calls.lock().unwrap()
    }

    /// Reply for one specific scripted turn, without consuming instance
    /// state. Used by durable front-ends where each provider request is a
    /// fresh activity execution; the turn index travels in the input so the
    /// history record is self-contained. Out-of-range indexes produce the
    /// automatic `finish` turn, mirroring `complete`.
    pub fn turn_reply(&self, index: usize) -> Result<Reply> {
        let script = self.script.lock().unwrap();
        match script.get(index) {
            Some(StubTurn::Fail(msg)) => anyhow::bail!("stub failure: {msg}"),
            Some(StubTurn::Reply { text, tool_calls }) => Ok(Reply {
                text: text.clone(),
                tool_calls: tool_calls
                    .iter()
                    .enumerate()
                    .map(|(i, (name, args))| ToolCall {
                        id: format!("stub-{index}-{i}"),
                        name: name.clone(),
                        arguments: args.clone(),
                    })
                    .collect(),
                usage: None,
            }),
            None => Ok(Reply {
                text: "Script exhausted; finishing.".into(),
                tool_calls: vec![ToolCall {
                    id: "stub-final".into(),
                    name: "finish".into(),
                    arguments: r#"{"summary":"script exhausted"}"#.into(),
                }],
                usage: None,
            }),
        }
    }
}

#[async_trait]
impl Provider for StubProvider {
    fn name(&self) -> &str {
        "stub"
    }
    fn model(&self) -> &str {
        &self.model
    }

    async fn complete(&self, _messages: &[Message], _tools: &[Value]) -> Result<Reply> {
        *self.calls.lock().unwrap() += 1;
        let turn = self.script.lock().unwrap().pop_front();
        match turn {
            Some(StubTurn::Fail(msg)) => anyhow::bail!("stub failure: {msg}"),
            Some(StubTurn::Reply { text, tool_calls }) => Ok(Reply {
                text,
                tool_calls: tool_calls
                    .into_iter()
                    .enumerate()
                    .map(|(i, (name, args))| ToolCall {
                        id: format!("stub-{i}"),
                        name,
                        arguments: args,
                    })
                    .collect(),
                usage: None,
            }),
            None => Ok(Reply {
                text: "Script exhausted; finishing.".into(),
                tool_calls: vec![ToolCall {
                    id: "stub-final".into(),
                    name: "finish".into(),
                    arguments: r#"{"summary":"script exhausted"}"#.into(),
                }],
                usage: None,
            }),
        }
    }
}

// ----------------------------------------------------------------- tests --

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn stub_provider_pops_turns_and_finishes() {
        let p = StubProvider::new(vec![
            StubTurn::Reply {
                text: "reading".into(),
                tool_calls: vec![("read_file".into(), r#"{"path":"a.txt"}"#.into())],
            },
            StubTurn::Fail("boom".to_string()),
        ]);
        let tools = vec![];
        let r1 = p.complete(&[Message::user("hi")], &tools).await.unwrap();
        assert_eq!(r1.tool_calls[0].name, "read_file");
        assert!(p.complete(&[Message::user("hi")], &tools).await.is_err());
        let r3 = p.complete(&[Message::user("hi")], &tools).await.unwrap();
        assert_eq!(r3.tool_calls[0].name, "finish");
        assert_eq!(p.request_count(), 3);
    }

    #[tokio::test]
    async fn openai_parses_tool_calls() {
        let mut server = mockito::Server::new_async().await;
        let url = server.url();
        server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_body(
                r#"{"choices":[{"message":{"content":"ok","tool_calls":[{"id":"c1","function":{"name":"write_file","arguments":"{\"path\":\"x\"}"}}]}}],"usage":{"total_tokens":42}}"#,
            )
            .create_async()
            .await;
        let p = OpenAiProvider::new(url, "key", "m");
        let r = p.complete(&[Message::user("u")], &[]).await.unwrap();
        assert_eq!(r.tool_calls[0].name, "write_file");
        assert_eq!(r.usage.unwrap()["total_tokens"], 42);
    }

    #[tokio::test]
    async fn anthropic_parses_content_blocks() {
        let mut server = mockito::Server::new_async().await;
        let url = server.url();
        let _m = server
            .mock("POST", "/v1/messages")
            .with_status(200)
            .with_body(
                r#"{"content":[{"type":"text","text":"done"},{"type":"tool_use","id":"t1","name":"finish","input":{"summary":"ok"}}]}"#,
            )
            .create_async()
            .await;
        let p = AnthropicProvider::new(url, "key", "m");
        let r = p
            .complete(&[Message::system("sys"), Message::user("do it")], &[])
            .await
            .unwrap();
        assert_eq!(r.tool_calls[0].name, "finish");
        assert!(r.text.contains("done"));
    }

    #[test]
    fn anthropic_message_conversion() {
        let msgs = vec![
            Message::system("sys"),
            Message::user("do it"),
            Message::assistant_tools(
                "working",
                json!([{"id": "t1", "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"a\"}"}}]),
            ),
            Message::tool("t1", "read_file", "contents here"),
        ];
        let out = anthropic_messages(&msgs);
        assert_eq!(out[0], json!({"role": "user", "content": "do it"}));
        let asst = &out[1];
        assert_eq!(asst["content"][0]["type"], "text");
        assert_eq!(asst["content"][1]["type"], "tool_use");
        assert_eq!(asst["content"][1]["input"], json!({"path": "a"}));
        let result = &out[2];
        assert_eq!(result["content"][0]["type"], "tool_result");
        assert_eq!(result["content"][0]["tool_use_id"], "t1");
    }

    /// The borrowed-serialization request builders must produce exactly
    /// the wire payload the old `json!`/`anthropic_messages` construction
    /// produced (parsed-value equality; key order may differ), including
    /// edge cases: multiple system messages, empty assistant content,
    /// invalid tool-call arguments, a tool result with no id, and a tool
    /// schema missing fields.
    #[test]
    fn request_bodies_match_legacy_wire_format() {
        let msgs = vec![
            Message::system("sys one"),
            Message::system("sys two"),
            Message::user("do it"),
            Message::assistant_tools(
                "working",
                json!([{"id": "t1", "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"a\"}"}},
                       {"id": "t2", "type": "function",
                    "function": {"name": "grep", "arguments": "not json"}}]),
            ),
            Message::tool("t1", "read_file", "contents here"),
            Message { role: "tool".into(), content: "orphan".into(), tool_call_id: None, tool_calls: None },
            Message::assistant(""),
            Message::assistant("final answer"),
        ];
        let tools = vec![
            json!({"type": "function", "function": {"name": "read_file",
                "description": "read", "parameters": {"type": "object"}}}),
            json!({"type": "function", "function": {"name": "bare"}}),
        ];

        let legacy_openai = json!({
            "model": "m", "messages": msgs, "tools": tools, "tool_choice": "auto",
        });
        let current_openai: Value =
            serde_json::from_slice(&openai_request_body("m", &msgs, &tools).unwrap()).unwrap();
        assert_eq!(current_openai, legacy_openai);

        let legacy_anthropic = json!({
            "model": "m",
            "max_tokens": 8192,
            "system": "sys one\nsys two",
            "messages": anthropic_messages(&msgs),
            "tools": tools.iter().map(|t| json!({
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            })).collect::<Vec<_>>(),
        });
        let current_anthropic: Value =
            serde_json::from_slice(&anthropic_request_body("m", &msgs, &tools).unwrap()).unwrap();
        assert_eq!(current_anthropic, legacy_anthropic);

        // No system message at all: legacy sent `"system": ""`.
        let bare = vec![Message::user("hi")];
        let body: Value =
            serde_json::from_slice(&anthropic_request_body("m", &bare, &[]).unwrap()).unwrap();
        assert_eq!(body["system"], json!(""));
        assert_eq!(body["messages"], json!([{"role": "user", "content": "hi"}]));
    }
}
