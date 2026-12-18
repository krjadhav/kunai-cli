//! Built-in tools: read, write, edit, list, grep, bash (opt-in), finish.
//!
//! Tools are JSON-Schema-described so any provider can present them; the
//! agent loop dispatches by name and feeds results back as tool messages.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::workspace::Workspace;

/// Tool execution context shared by every tool.
pub struct ToolCtx<'a> {
    pub ws: &'a Workspace,
    pub allow_bash: bool,
    pub bash_timeout_secs: u64,
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn schema(&self) -> Value;
    async fn run(&self, ctx: &ToolCtx, args: &Value) -> Result<String>;
}

fn arg<'v>(args: &'v Value, name: &str) -> Result<&'v str> {
    args[name]
        .as_str()
        .with_context(|| format!("missing string argument `{name}`"))
}

fn schemas(tools: &[&dyn Tool]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name(),
                    "description": t.description(),
                    "parameters": t.schema(),
                }
            })
        })
        .collect()
}

pub fn builtin_tools(allow_bash: bool) -> Vec<Box<dyn Tool>> {
    let mut v: Vec<Box<dyn Tool>> = vec![
        Box::new(ReadFile),
        Box::new(WriteFile),
        Box::new(EditFile),
        Box::new(ListDir),
        Box::new(Grep),
        Box::new(Finish),
    ];
    if allow_bash {
        v.insert(5, Box::new(Bash));
    }
    v
}

pub fn builtin_schemas(allow_bash: bool) -> Vec<Value> {
    let v = builtin_tools(allow_bash);
    schemas(&v.iter().map(|t| t.as_ref() as &dyn Tool).collect::<Vec<_>>())
}

pub async fn dispatch(ctx: &ToolCtx<'_>, name: &str, args: &Value) -> Result<String> {
    for t in builtin_tools(ctx.allow_bash) {
        if t.name() == name {
            return t.run(ctx, args).await;
        }
    }
    anyhow::bail!("unknown tool: {name}")
}

struct ReadFile;
#[async_trait]
impl Tool for ReadFile {
    fn name(&self) -> &'static str {
        "read_file"
    }
    fn description(&self) -> &'static str {
        "Read a UTF-8 text file inside the workspace. Optionally limit with offset/limit (lines)."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "offset": { "type": "integer", "description": "1-based start line" },
                "limit": { "type": "integer", "description": "max lines" }
            },
            "required": ["path"]
        })
    }
    async fn run(&self, ctx: &ToolCtx, args: &Value) -> Result<String> {
        let path = ctx.ws.resolve_existing(arg(args, "path")?)?;
        let text = tokio::fs::read_to_string(&path).await?;
        let lines: Vec<&str> = text.lines().collect();
        let offset = args["offset"].as_u64().unwrap_or(1).max(1) as usize;
        let limit = args["limit"].as_u64().unwrap_or(2000) as usize;
        let slice = lines
            .iter()
            .skip(offset - 1)
            .take(limit)
            .copied()
            .collect::<Vec<_>>()
            .join("\n");
        let truncated = lines.len() > offset - 1 + limit;
        Ok(format!(
            "{slice}{}",
            if truncated { "\n[truncated]" } else { "" }
        ))
    }
}

struct WriteFile;
#[async_trait]
impl Tool for WriteFile {
    fn name(&self) -> &'static str {
        "write_file"
    }
    fn description(&self) -> &'static str {
        "Write (create or overwrite) a UTF-8 text file inside the workspace."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "content": { "type": "string" }
            },
            "required": ["path", "content"]
        })
    }
    async fn run(&self, ctx: &ToolCtx, args: &Value) -> Result<String> {
        let path = ctx.ws.resolve_for_write(arg(args, "path")?)?;
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let content = arg(args, "content")?;
        tokio::fs::write(&path, content).await?;
        Ok(format!("wrote {} ({} bytes)", path.display(), content.len()))
    }
}

struct EditFile;
#[async_trait]
impl Tool for EditFile {
    fn name(&self) -> &'static str {
        "edit_file"
    }
    fn description(&self) -> &'static str {
        "Replace exactly one occurrence of `old` with `new` in a workspace file."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "old": { "type": "string" },
                "new": { "type": "string" }
            },
            "required": ["path", "old", "new"]
        })
    }
    async fn run(&self, ctx: &ToolCtx, args: &Value) -> Result<String> {
        let path = ctx.ws.resolve_existing(arg(args, "path")?)?;
        let old = arg(args, "old")?;
        let new = arg(args, "new")?;
        let text = tokio::fs::read_to_string(&path).await?;
        let count = text.matches(old).count();
        if count != 1 {
            anyhow::bail!("expected exactly 1 occurrence of `old`, found {count}");
        }
        tokio::fs::write(&path, text.replacen(old, new, 1)).await?;
        Ok(format!("edited {}", path.display()))
    }
}

struct ListDir;
#[async_trait]
impl Tool for ListDir {
    fn name(&self) -> &'static str {
        "list_dir"
    }
    fn description(&self) -> &'static str {
        "List files and directories (one level) inside the workspace."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "path": { "type": "string" } }
        })
    }
    async fn run(&self, ctx: &ToolCtx, args: &Value) -> Result<String> {
        let path = ctx
            .ws
            .resolve(args["path"].as_str().unwrap_or("."))?;
        let mut entries = tokio::fs::read_dir(&path).await?;
        let mut out = Vec::new();
        while let Some(e) = entries.next_entry().await? {
            let name = e.file_name().to_string_lossy().into_owned();
            let ty = if e.file_type().await?.is_dir() { "d" } else { "f" };
            out.push(format!("{ty} {name}"));
        }
        out.sort();
        Ok(out.join("\n"))
    }
}

struct Grep;
#[async_trait]
impl Tool for Grep {
    fn name(&self) -> &'static str {
        "grep"
    }
    fn description(&self) -> &'static str {
        "Search files under the workspace for a literal string. Returns matching lines with path:line. Discovered .git, target and node_modules directories are skipped; pass path pointing into one to search it explicitly."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string" },
                "path": { "type": "string", "description": "subdir to search, default whole workspace (skipping discovered .git/target/node_modules; an explicit path into one of those searches it)" },
                "max_results": { "type": "integer" }
            },
            "required": ["pattern"]
        })
    }
    async fn run(&self, ctx: &ToolCtx, args: &Value) -> Result<String> {
        let pattern = arg(args, "pattern")?;
        let base = ctx.ws.resolve(args["path"].as_str().unwrap_or("."))?;
        let max = args["max_results"].as_u64().unwrap_or(50) as usize;
        let mut hits = 0usize;
        let mut out = Vec::new();
        let mut stack = vec![base];
        while let Some(dir) = stack.pop() {
            if hits >= max {
                break;
            }
            let mut entries = match tokio::fs::read_dir(&dir).await {
                Ok(e) => e,
                Err(_) => continue,
            };
            while let Some(e) = entries.next_entry().await? {
                if hits >= max {
                    break;
                }
                let p = e.path();
                let ft = e.file_type().await?;
                if ft.is_dir() {
                    // VCS metadata and build output dwarf the source tree
                    // and are never what a search is looking for.
                    if !matches!(
                        e.file_name().to_str(),
                        Some(".git" | "target" | "node_modules")
                    ) {
                        stack.push(p);
                    }
                } else if ft.is_file() && p.metadata().map(|m| m.len()).unwrap_or(0) < 1_000_000 {
                    let Ok(text) = tokio::fs::read_to_string(&p).await else {
                        continue; // binary or non-UTF8
                    };
                    // Most files don't match: one substring scan beats
                    // splitting every file into lines to check each one.
                    if !text.contains(pattern) {
                        continue;
                    }
                    let rel = p
                        .strip_prefix(ctx.ws.root())
                        .unwrap_or(&p)
                        .display()
                        .to_string();
                    for (i, line) in text.lines().enumerate() {
                        if line.contains(pattern) {
                            hits += 1;
                            out.push(format!("{rel}:{}: {}", i + 1, line.chars().take(200).collect::<String>()));
                            if hits >= max {
                                break;
                            }
                        }
                    }
                }
            }
        }
        if out.is_empty() {
            Ok("no matches".into())
        } else {
            Ok(out.join("\n"))
        }
    }
}

struct Bash;
#[async_trait]
impl Tool for Bash {
    fn name(&self) -> &'static str {
        "bash"
    }
    fn description(&self) -> &'static str {
        "Run a shell command with the workspace as cwd. Truncates long output."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "command": { "type": "string" } },
            "required": ["command"]
        })
    }
    async fn run(&self, ctx: &ToolCtx, args: &Value) -> Result<String> {
        let command = arg(args, "command")?;
        let out = tokio::time::timeout(
            std::time::Duration::from_secs(ctx.bash_timeout_secs),
            tokio::process::Command::new("/bin/bash")
                .arg("-c")
                .arg(command)
                .current_dir(ctx.ws.root())
                .output(),
        )
        .await
        .context("bash: timed out")??;
        let mut s = String::new();
        s.push_str(&String::from_utf8_lossy(&out.stdout));
        if !out.stderr.is_empty() {
            s.push_str("\n[stderr]\n");
            s.push_str(&String::from_utf8_lossy(&out.stderr));
        }
        s.push_str(&format!("\n[exit {}]", out.status.code().unwrap_or(-1)));
        Ok(s.chars().take(10_000).collect())
    }
}

struct Finish;
#[async_trait]
impl Tool for Finish {
    fn name(&self) -> &'static str {
        "finish"
    }
    fn description(&self) -> &'static str {
        "End the session. Call this when the task is complete."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "summary": { "type": "string" } },
            "required": ["summary"]
        })
    }
    async fn run(&self, _ctx: &ToolCtx, args: &Value) -> Result<String> {
        Ok(format!("finished: {}", args["summary"].as_str().unwrap_or("(no summary)")))
    }
}

/// Collate per-tool usage counts for status lines and the UI.
pub fn usage_counts(history: &[crate::agent::Turn]) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for t in history {
        for c in &t.tool_calls {
            *m.entry(c.name.clone()).or_default() += 1;
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(ws: &Workspace) -> ToolCtx<'_> {
        ToolCtx { ws, allow_bash: false, bash_timeout_secs: 5 }
    }

    #[tokio::test]
    async fn grep_finds_matches_and_skips_build_and_vcs_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("a.rs"), "let needle = 1;\n").unwrap();
        for dir in [".git", "target", "node_modules"] {
            std::fs::create_dir_all(tmp.path().join(dir)).unwrap();
            std::fs::write(tmp.path().join(dir).join("b.rs"), "let needle = 2;\n").unwrap();
        }
        let ws = Workspace::new(tmp.path()).unwrap();
        let out = dispatch(&ctx(&ws), "grep", &json!({"pattern": "needle"})).await.unwrap();
        assert!(out.contains("a.rs:1:"), "{out}");
        assert!(!out.contains("b.rs"), "{out}");
    }

    /// 2,000 source files (~4 KB each, needle in 5) plus a target/ tree of
    /// 2,000 more. Run: cargo test --release -p kunai-core grep_bench -- --ignored --nocapture
    #[tokio::test]
    #[ignore]
    async fn grep_bench() {
        let tmp = tempfile::tempdir().unwrap();
        let body = "fn example() { let x = compute_something(42); }\n".repeat(80);
        for d in 0..20 {
            let dir = tmp.path().join(format!("src{d}"));
            std::fs::create_dir_all(&dir).unwrap();
            for f in 0..100 {
                let mut text = body.clone();
                if d == 0 && f < 5 {
                    text.push_str("let needle = 1;\n");
                }
                std::fs::write(dir.join(format!("f{f}.rs")), text).unwrap();
            }
        }
        let target = tmp.path().join("target/debug/deps");
        std::fs::create_dir_all(&target).unwrap();
        for f in 0..2000 {
            std::fs::write(target.join(format!("dep{f}.d")), &body).unwrap();
        }
        let ws = Workspace::new(tmp.path()).unwrap();
        for trial in 0..5 {
            let t0 = std::time::Instant::now();
            let out = dispatch(&ctx(&ws), "grep", &json!({"pattern": "needle"})).await.unwrap();
            println!("trial {trial}: {:?} ({} hits)", t0.elapsed(), out.lines().count());
        }
    }
}
