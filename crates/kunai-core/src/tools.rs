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

/// How many files grep scans concurrently. The CLI runs a
/// current_thread runtime (cheap for swarm use), so scan tasks go to
/// tokio's blocking pool, where read + UTF-8 validation + substring
/// scan genuinely overlap. `KUNAI_GREP_CONCURRENCY=1` pins grep back
/// to one file at a time (swarm hosts, A/B measurement).
fn grep_concurrency() -> usize {
    std::env::var("KUNAI_GREP_CONCURRENCY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16)
        .clamp(1, 64)
}

/// Sliding-window dispatch (default) refills a scan slot as soon as
/// one file finishes, interleaving the walk, so one large file does
/// not gate the next batch while the other slots idle.
/// `KUNAI_GREP_DISPATCH=batch` restores the previous batch-barrier
/// dispatch (A/B measurement, rollback).
fn grep_window_dispatch() -> bool {
    std::env::var("KUNAI_GREP_DISPATCH").map_or(true, |v| v != "batch")
}

/// Scan one file for `pattern`, collecting at most `limit` hit lines.
/// Returns the hits and whether further matching lines were left
/// uncollected. Non-UTF8/unreadable files yield no hits.
fn grep_scan_file(
    path: std::path::PathBuf,
    rel: String,
    pattern: String,
    limit: usize,
) -> (Vec<String>, bool) {
    let Ok(text) = std::fs::read_to_string(&path) else {
        return (Vec::new(), false); // binary or non-UTF8
    };
    // Most files don't match: one substring scan beats splitting every
    // file into lines to check each one.
    if !text.contains(&pattern) {
        return (Vec::new(), false);
    }
    let mut hits = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.contains(&pattern) {
            if hits.len() >= limit {
                return (hits, true);
            }
            hits.push(format!(
                "{rel}:{}: {}",
                i + 1,
                line.chars().take(200).collect::<String>()
            ));
        }
    }
    (hits, false)
}

struct Grep;
#[async_trait]
impl Tool for Grep {
    fn name(&self) -> &'static str {
        "grep"
    }
    fn description(&self) -> &'static str {
        "Search files under the workspace for a literal string. Returns matching lines with path:line. Skips .git/target/node_modules subdirectories (pass an explicit path to search them) and stops after scanning max_bytes total (default 16 MB), reporting truncation when it does."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string" },
                "path": { "type": "string", "description": "subdir to search, default whole workspace" },
                "max_results": { "type": "integer" },
                "max_bytes": { "type": "integer", "description": "cap on total bytes scanned, default 16000000, clamped to 1..=64000000" }
            },
            "required": ["pattern"]
        })
    }
    async fn run(&self, ctx: &ToolCtx, args: &Value) -> Result<String> {
        let pattern = arg(args, "pattern")?.to_string();
        let base = ctx.ws.resolve(args["path"].as_str().unwrap_or("."))?;
        let max = args["max_results"].as_u64().unwrap_or(50) as usize;
        // Per-file (1 MB) and per-result caps still allow unbounded total
        // work when the needle is absent or rare: every file is read.
        // Bound the total bytes scanned; the caller can raise the cap
        // (to 64 MB) or narrow `path` when truncation is reported.
        let max_bytes = args["max_bytes"]
            .as_u64()
            .unwrap_or(16_000_000)
            .clamp(1, 64_000_000);
        let max_results_marker =
            format!("[truncated: stopped at max_results={max}; more matches may exist]");
        let mut hits = 0usize;
        let mut scanned: u64 = 0;
        let mut truncated: Option<String> = None;
        let mut out = Vec::new();
        // Walk and scan with up to `concurrency` files in flight on
        // the blocking pool. The walk (and its max_bytes accounting)
        // stays sequential and resumable, so the byte bound is
        // exactly as before; results are folded back in walk order,
        // so output order matches a sequential scan. Sliding-window
        // dispatch (default) refills each slot as its scan completes,
        // interleaving the walk, so a large file cannot gate the
        // next batch while other slots idle on size-skewed trees.
        // Batch dispatch (KUNAI_GREP_DISPATCH=batch) waits for the
        // whole batch before walking further. Either way, filling
        // max_results may read up to `concurrency - 1` files past the
        // last needed hit (output still capped).
        let concurrency = grep_concurrency();
        let window = grep_window_dispatch();
        let mut stack = vec![base];
        let mut entries: Option<tokio::fs::ReadDir> = None;
        let mut walk_done = false;
        if max == 0 {
            truncated = Some(max_results_marker.clone());
            walk_done = true;
        }
        let mut set = tokio::task::JoinSet::new();
        // Completed scans awaiting in-order folding, by walk sequence.
        let mut pending: std::collections::BTreeMap<usize, (Vec<String>, bool)> =
            std::collections::BTreeMap::new();
        let mut next_seq = 0usize;
        let mut fold_seq = 0usize;
        let mut stop = false;
        while !stop {
            // Fill free slots from the walk. In batch mode, only fill
            // when nothing is in flight or awaiting folding: that
            // barrier is exactly what window mode removes.
            while set.len() < concurrency
                && !walk_done
                && (window || (set.is_empty() && pending.is_empty()))
            {
                // Walk to the next scannable file, if any remains.
                let file = loop {
                    if entries.is_none() {
                        match stack.pop() {
                            Some(dir) => match tokio::fs::read_dir(&dir).await {
                                Ok(e) => entries = Some(e),
                                Err(_) => continue,
                            },
                            None => {
                                walk_done = true;
                                break None;
                            }
                        }
                    }
                    let Some(e) = entries.as_mut().unwrap().next_entry().await? else {
                        entries = None;
                        continue;
                    };
                    let p = e.path();
                    let ft = e.file_type().await?;
                    if ft.is_dir() {
                        // VCS metadata and build output dwarf the source
                        // tree and are never what a search is looking for.
                        if !matches!(
                            e.file_name().to_str(),
                            Some(".git" | "target" | "node_modules")
                        ) {
                            stack.push(p);
                        }
                    } else if ft.is_file() {
                        let len = p.metadata().map(|m| m.len()).unwrap_or(0);
                        if len >= 1_000_000 {
                            continue;
                        }
                        // Checked before dispatch, so scanned can
                        // overshoot the cap by at most one file
                        // (< 1 MB), as before.
                        if scanned >= max_bytes {
                            truncated = Some(format!(
                                "[truncated: stopped after scanning {scanned} bytes (max_bytes={max_bytes}); results may be incomplete — narrow `path` or raise `max_bytes`]"
                            ));
                            walk_done = true;
                            break None;
                        }
                        scanned += len;
                        let rel = p
                            .strip_prefix(ctx.ws.root())
                            .unwrap_or(&p)
                            .display()
                            .to_string();
                        break Some((p, rel));
                    }
                };
                let Some((p, rel)) = file else { break };
                let seq = next_seq;
                next_seq += 1;
                let pattern = pattern.clone();
                set.spawn_blocking(move || (seq, grep_scan_file(p, rel, pattern, max)));
            }
            if set.is_empty() {
                break;
            }
            let (seq, result) = set.join_next().await.unwrap()?;
            pending.insert(seq, result);
            // Fold every contiguous result now available, in walk order.
            while let Some((file_hits, more_in_file)) = pending.remove(&fold_seq) {
                fold_seq += 1;
                let take = file_hits.len().min(max - hits);
                out.extend(file_hits[..take].iter().cloned());
                hits += take;
                if hits >= max {
                    // Say so only if more matches are known or
                    // possible: uncollected/discarded hits in this
                    // file, hits already folded-pending, scans still
                    // in flight, or an unfinished walk. A quota filled
                    // exactly as the tree ends is a complete result,
                    // not a truncation.
                    let mut more_known = more_in_file
                        || take < file_hits.len()
                        || pending.values().any(|(h, _)| !h.is_empty());
                    if !more_known && walk_done && truncated.is_none() {
                        // Tree exhausted but scans still in flight:
                        // drain the bounded window so a quota filled
                        // exactly at the end is not misreported as
                        // truncated (batch dispatch knew this for free).
                        while let Some(joined) = set.join_next().await {
                            let (seq, result) = joined?;
                            more_known |= !result.0.is_empty();
                            pending.insert(seq, result);
                        }
                    }
                    if truncated.is_none() && (more_known || !set.is_empty() || !walk_done) {
                        truncated = Some(max_results_marker.clone());
                    }
                    stop = true;
                    break;
                }
            }
        }
        // Dropping `set` abandons in-flight scans past max_results;
        // blocking-pool reads already running finish detached, bounded
        // by the concurrency window as before.
        // A truncated scan must never read as a complete one: partial
        // hits and "no matches" both carry the truncation marker.
        match (out.is_empty(), truncated) {
            (true, None) => Ok("no matches".into()),
            (true, Some(t)) => Ok(format!("no matches in scanned portion\n{t}")),
            (false, None) => Ok(out.join("\n")),
            (false, Some(t)) => Ok(format!("{}\n{t}", out.join("\n"))),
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

    #[tokio::test]
    async fn grep_total_bytes_cap_truncates_and_says_so() {
        let tmp = tempfile::tempdir().unwrap();
        // 10 files of 101 bytes each, every one matching.
        let body = format!("needle {}\n", "x".repeat(93));
        assert_eq!(body.len(), 101);
        for f in 0..10 {
            std::fs::write(tmp.path().join(format!("f{f}.rs")), &body).unwrap();
        }
        let ws = Workspace::new(tmp.path()).unwrap();

        // Cap below the corpus size: some hits, but not all, and the
        // truncation must be reported rather than silently partial.
        let out = dispatch(
            &ctx(&ws),
            "grep",
            &json!({"pattern": "needle", "max_bytes": 150}),
        )
        .await
        .unwrap();
        let hits = out.lines().filter(|l| l.contains(":1:")).count();
        assert!((1..10).contains(&hits), "hits={hits} out={out}");
        assert!(out.contains("[truncated"), "{out}");

        // No matches within the scanned portion must not read as a
        // definitive "no matches" for the whole tree.
        let out = dispatch(
            &ctx(&ws),
            "grep",
            &json!({"pattern": "absent", "max_bytes": 150}),
        )
        .await
        .unwrap();
        assert!(out.contains("no matches in scanned"), "{out}");
        assert!(out.contains("[truncated"), "{out}");

        // Cap above the corpus size: complete results, no marker.
        let out = dispatch(
            &ctx(&ws),
            "grep",
            &json!({"pattern": "needle", "max_bytes": 1_000_000}),
        )
        .await
        .unwrap();
        assert_eq!(out.lines().filter(|l| l.contains(":1:")).count(), 10, "{out}");
        assert!(!out.contains("[truncated"), "{out}");
    }

    /// 6,000 files (~3.9 KB each, ~23.5 MB total), needle absent, so the
    /// scan cannot stop early on max_results. Interleaves a capped scan
    /// (max_bytes=2 MB) with an effectively uncapped one (64 MB) so VM
    /// contention hits both. Run:
    /// cargo test --release -p kunai-core grep_cap_bench -- --ignored --nocapture
    #[tokio::test]
    #[ignore]
    async fn grep_cap_bench() {
        let tmp = tempfile::tempdir().unwrap();
        let body = "fn example() { let x = compute_something(42); }\n".repeat(80);
        for d in 0..40 {
            let dir = tmp.path().join(format!("src{d}"));
            std::fs::create_dir_all(&dir).unwrap();
            for f in 0..150 {
                std::fs::write(dir.join(format!("f{f}.rs")), &body).unwrap();
            }
        }
        let ws = Workspace::new(tmp.path()).unwrap();
        for trial in 0..5 {
            for (label, max_bytes) in [("uncapped", 64_000_000u64), ("capped2mb", 2_000_000)] {
                let t0 = std::time::Instant::now();
                let out = dispatch(
                    &ctx(&ws),
                    "grep",
                    &json!({"pattern": "needle_absent_xyz", "max_bytes": max_bytes}),
                )
                .await
                .unwrap();
                println!(
                    "trial {trial} {label}: {:?} truncated={}",
                    t0.elapsed(),
                    out.contains("[truncated")
                );
            }
        }
    }

    #[tokio::test]
    async fn grep_max_results_exact_end_and_binary_skip() {
        let tmp = tempfile::tempdir().unwrap();
        for f in 0..10 {
            std::fs::write(tmp.path().join(format!("f{f}.rs")), "needle\n").unwrap();
        }
        // Non-UTF8 file containing the needle bytes: skipped, not fatal.
        std::fs::write(tmp.path().join("bin.dat"), b"\xff\xfe needle \xff").unwrap();
        let ws = Workspace::new(tmp.path()).unwrap();

        // Quota filled exactly as the tree ends: complete, no marker.
        let out = dispatch(
            &ctx(&ws),
            "grep",
            &json!({"pattern": "needle", "max_results": 10}),
        )
        .await
        .unwrap();
        assert_eq!(out.lines().filter(|l| l.contains(":1:")).count(), 10, "{out}");
        assert!(!out.contains("bin.dat"), "{out}");
        assert!(!out.contains("[truncated"), "{out}");

        // Quota filled with matches remaining: capped and says so.
        let out = dispatch(
            &ctx(&ws),
            "grep",
            &json!({"pattern": "needle", "max_results": 9}),
        )
        .await
        .unwrap();
        assert_eq!(out.lines().filter(|l| l.contains(":1:")).count(), 9, "{out}");
        assert!(out.contains("[truncated"), "{out}");
    }

    #[tokio::test]
    async fn grep_output_order_stable_across_runs_despite_size_skew() {
        let tmp = tempfile::tempdir().unwrap();
        // 40 matching files (> one parallel batch), sizes skewed so
        // concurrent scans would finish out of walk order if completion
        // order leaked into the output.
        for f in 0..40 {
            let pad = "x".repeat((40 - f) * 4_000);
            std::fs::write(
                tmp.path().join(format!("f{f:02}.rs")),
                format!("{pad}\nneedle {f}\n"),
            )
            .unwrap();
        }
        let ws = Workspace::new(tmp.path()).unwrap();
        let args = json!({"pattern": "needle", "max_results": 100});
        let first = dispatch(&ctx(&ws), "grep", &args).await.unwrap();
        assert_eq!(first.lines().count(), 40, "{first}");
        for _ in 0..3 {
            let again = dispatch(&ctx(&ws), "grep", &args).await.unwrap();
            assert_eq!(again, first);
        }
    }

    /// Absent needle over 6,000 files (~3.9 KB each, ~23.5 MB, uncapped)
    /// plus a frequent needle (every file matches, default max_results
    /// stops the scan early). Interleaves KUNAI_GREP_CONCURRENCY=1 and
    /// =16, alternating order per trial, so VM contention hits both.
    /// Run alone (env var is process-wide):
    /// cargo test --release -p kunai-core grep_parallel_bench -- --ignored --nocapture --test-threads=1
    #[tokio::test]
    #[ignore]
    async fn grep_parallel_bench() {
        let body = "fn example() { let x = compute_something(42); }\n".repeat(80);
        let absent = tempfile::tempdir().unwrap();
        for d in 0..40 {
            let dir = absent.path().join(format!("src{d}"));
            std::fs::create_dir_all(&dir).unwrap();
            for f in 0..150 {
                std::fs::write(dir.join(format!("f{f}.rs")), &body).unwrap();
            }
        }
        let absent_ws = Workspace::new(absent.path()).unwrap();

        let frequent = tempfile::tempdir().unwrap();
        let fbody = format!("{body}let needle = 1;\n");
        for d in 0..20 {
            let dir = frequent.path().join(format!("src{d}"));
            std::fs::create_dir_all(&dir).unwrap();
            for f in 0..100 {
                std::fs::write(dir.join(format!("f{f}.rs")), &fbody).unwrap();
            }
        }
        let frequent_ws = Workspace::new(frequent.path()).unwrap();

        for trial in 0..5 {
            let order: [usize; 2] = if trial % 2 == 0 { [1, 16] } else { [16, 1] };
            for conc in order {
                std::env::set_var("KUNAI_GREP_CONCURRENCY", conc.to_string());
                let t0 = std::time::Instant::now();
                let out = dispatch(
                    &ctx(&absent_ws),
                    "grep",
                    &json!({"pattern": "needle_absent_xyz", "max_bytes": 64_000_000u64}),
                )
                .await
                .unwrap();
                assert_eq!(out, "no matches");
                println!(
                    "trial {trial} absent conc={conc}: {:.1}ms",
                    t0.elapsed().as_secs_f64() * 1e3
                );
                let t0 = std::time::Instant::now();
                let out = dispatch(&ctx(&frequent_ws), "grep", &json!({"pattern": "needle"}))
                    .await
                    .unwrap();
                assert_eq!(out.lines().filter(|l| l.contains(":81:")).count(), 50, "{out}");
                assert!(out.contains("[truncated"), "{out}");
                println!(
                    "trial {trial} frequent conc={conc}: {:.1}ms",
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        std::env::remove_var("KUNAI_GREP_CONCURRENCY");
    }

    #[tokio::test]
    async fn grep_batch_and_window_dispatch_agree_on_skewed_tree() {
        let tmp = tempfile::tempdir().unwrap();
        // One large file per dir among small ones: the shape where
        // batch dispatch head-of-line blocks. Both dispatch modes
        // must return byte-identical output, capped or not.
        for d in 0..6 {
            let dir = tmp.path().join(format!("src{d}"));
            std::fs::create_dir_all(&dir).unwrap();
            let pad = "x".repeat(200_000);
            std::fs::write(dir.join("big.rs"), format!("{pad}\nneedle big{d}\n")).unwrap();
            for f in 0..15 {
                std::fs::write(dir.join(format!("f{f}.rs")), format!("needle {d}-{f}\n")).unwrap();
            }
        }
        let ws = Workspace::new(tmp.path()).unwrap();
        for args in [
            json!({"pattern": "needle", "max_results": 200}),
            json!({"pattern": "needle", "max_results": 20}),
            json!({"pattern": "needle", "max_bytes": 300_000u64}),
            json!({"pattern": "absent_xyz"}),
        ] {
            std::env::set_var("KUNAI_GREP_DISPATCH", "batch");
            let batch = dispatch(&ctx(&ws), "grep", &args).await.unwrap();
            std::env::set_var("KUNAI_GREP_DISPATCH", "window");
            let window = dispatch(&ctx(&ws), "grep", &args).await.unwrap();
            assert_eq!(batch, window, "args={args}");
        }
        std::env::remove_var("KUNAI_GREP_DISPATCH");
    }

    /// Size-skewed corpus: 48 dirs x (1 x ~900 KB + 15 x ~100 B) =
    /// 768 files, ~43 MB, absent needle. Each dir is exactly one
    /// concurrency-16 batch, so batch dispatch gates every batch on
    /// its one large file while 15 slots idle; sliding-window
    /// dispatch should refill slots from the next dir instead.
    /// Interleaves KUNAI_GREP_DISPATCH=batch and =window, alternating
    /// order per trial. Run alone (env var is process-wide):
    /// cargo test --release -p kunai-core grep_skew_bench -- --ignored --nocapture --test-threads=1
    #[tokio::test]
    #[ignore]
    async fn grep_skew_bench() {
        let big = "fn example() { let x = compute_something(42); }\n".repeat(19_000);
        let small = "fn tiny() {}\n".repeat(7);
        let tmp = tempfile::tempdir().unwrap();
        for d in 0..48 {
            let dir = tmp.path().join(format!("src{d}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("big.rs"), &big).unwrap();
            for f in 0..15 {
                std::fs::write(dir.join(format!("f{f}.rs")), &small).unwrap();
            }
        }
        let ws = Workspace::new(tmp.path()).unwrap();
        // Warm page cache / blocking pool before timing.
        let out = dispatch(
            &ctx(&ws),
            "grep",
            &json!({"pattern": "needle_absent_xyz", "max_bytes": 64_000_000u64}),
        )
        .await
        .unwrap();
        assert_eq!(out, "no matches");
        for trial in 0..7 {
            let order: [&str; 2] = if trial % 2 == 0 {
                ["batch", "window"]
            } else {
                ["window", "batch"]
            };
            for mode in order {
                std::env::set_var("KUNAI_GREP_DISPATCH", mode);
                let t0 = std::time::Instant::now();
                let out = dispatch(
                    &ctx(&ws),
                    "grep",
                    &json!({"pattern": "needle_absent_xyz", "max_bytes": 64_000_000u64}),
                )
                .await
                .unwrap();
                assert_eq!(out, "no matches");
                println!(
                    "trial {trial} skew dispatch={mode}: {:.1}ms",
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        std::env::remove_var("KUNAI_GREP_DISPATCH");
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
