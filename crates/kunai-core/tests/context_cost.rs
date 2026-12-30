//! Context-cost bench (ignored): cost of building one provider request
//! body as a function of conversation-history length. Every provider call
//! re-sends the whole history, so request construction is O(history) per
//! turn and O(history^2) over a session; on a phone-class Violet Agent
//! that constant factor is paid in allocations, memory bandwidth and
//! battery on every turn. The legacy path deep-clones every message
//! string into a `serde_json::Value` tree (`json!` /
//! `anthropic_messages`) and then serializes that tree again
//! (reqwest `.json(&body)`); the current path serializes borrowed
//! structs once. Both are measured here, interleaved, so the comparison
//! is reproducible from this file alone.
//!
//! Run: cargo test --release -p kunai-core --test context_cost -- --ignored --nocapture

use std::hint::black_box;
use std::time::Instant;

use kunai_core::provider::{
    anthropic_messages, anthropic_request_body, openai_request_body, Message,
};
use kunai_core::tools::builtin_schemas;
use serde_json::{json, Value};

/// History shaped like a long agent session: system prompt, then turns of
/// user / assistant-with-tool-call / tool result. Tool results dominate
/// real histories, so each is 2 KiB of text.
fn history(turns: usize) -> Vec<Message> {
    let mut msgs = vec![Message::system("s".repeat(600))];
    for t in 0..turns {
        msgs.push(Message::user(format!("turn {t}: read the next file and summarise it")));
        msgs.push(Message::assistant_tools(
            format!("reading file {t}"),
            json!([{"id": format!("call-{t}"), "type": "function",
                "function": {"name": "read_file",
                             "arguments": format!("{{\"path\":\"src/module_{t}.rs\"}}")}}]),
        ));
        let mut result = format!("src/module_{t}.rs contents:\n");
        while result.len() < 2048 {
            result.push_str("pub fn handler(req: Request) -> Response { route(req) }\n");
        }
        msgs.push(Message::tool(&format!("call-{t}"), "read_file", &result));
    }
    msgs
}

/// Pre-change OpenAI construction, verbatim: `json!` deep-clones the
/// history into a `Value`, reqwest `.json(&body)` serializes it again
/// (modelled here by `to_vec`, the same serde_json pass).
fn legacy_openai(model: &str, messages: &[Message], tools: &[Value]) -> Vec<u8> {
    let body = json!({
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    });
    serde_json::to_vec(&body).unwrap()
}

/// Pre-change Anthropic construction, verbatim: system join,
/// `anthropic_messages` (clones content, deep-clones tool-call arrays),
/// per-call tool-schema conversion, `json!`, serialize again.
fn legacy_anthropic(model: &str, messages: &[Message], tools: &[Value]) -> Vec<u8> {
    let system: String = messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let anthropic_msgs = anthropic_messages(messages);
    let anthropic_tools: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            })
        })
        .collect();
    let body = json!({
        "model": model,
        "max_tokens": 8192,
        "system": system,
        "messages": anthropic_msgs,
        "tools": anthropic_tools,
    });
    serde_json::to_vec(&body).unwrap()
}

fn median_ns(reps: usize, mut f: impl FnMut() -> Vec<u8>) -> (u128, usize) {
    // Warm up allocator / caches, and learn the body size.
    let size = f().len();
    let mut samples = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        let mut total = 0usize;
        for _ in 0..reps {
            total += black_box(f()).len();
        }
        assert_eq!(total, size * reps);
        samples.push(t.elapsed().as_nanos() / reps as u128);
    }
    samples.sort_unstable();
    (samples[3], size)
}

#[test]
#[ignore]
fn request_body_cost_vs_history_length() {
    let tools = builtin_schemas(false);
    println!("turns msgs content_KiB | openai legacy ns -> current ns (body B) | anthropic legacy ns -> current ns (body B)");
    for turns in [3usize, 33, 166, 333] {
        let msgs = history(turns);
        let content: usize = msgs.iter().map(|m| m.content.len()).sum();
        let reps = (20_000 / msgs.len()).clamp(30, 3_000);

        // Interleave legacy/current order across the two providers so a
        // noisy neighbour does not systematically favour one side.
        let (oa_legacy, oa_bytes) = median_ns(reps, || legacy_openai("m", &msgs, &tools));
        let (oa_current, oa_bytes2) =
            median_ns(reps, || openai_request_body("m", &msgs, &tools).unwrap());
        let (an_current, an_bytes2) =
            median_ns(reps, || anthropic_request_body("m", &msgs, &tools).unwrap());
        let (an_legacy, an_bytes) = median_ns(reps, || legacy_anthropic("m", &msgs, &tools));

        // Same wire payload, modulo key order: parsed values must match.
        assert_eq!(
            serde_json::from_slice::<Value>(&legacy_openai("m", &msgs, &tools)).unwrap(),
            serde_json::from_slice::<Value>(&openai_request_body("m", &msgs, &tools).unwrap())
                .unwrap()
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&legacy_anthropic("m", &msgs, &tools)).unwrap(),
            serde_json::from_slice::<Value>(&anthropic_request_body("m", &msgs, &tools).unwrap())
                .unwrap()
        );

        println!(
            "{turns:5} {:4} {:11} | {oa_legacy:>10} -> {oa_current:>10} ({oa_bytes}/{oa_bytes2}) | {an_legacy:>10} -> {an_current:>10} ({an_bytes}/{an_bytes2})",
            msgs.len(),
            content / 1024,
        );
    }
}
