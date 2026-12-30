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

/// Read lines `offset..offset + limit` (1-based `offset`) from `path`,
/// streaming through a buffered reader instead of loading the whole
/// file. Peak memory is the output plus one line buffer (reused, so
/// its capacity is the longest line skipped or taken) plus the
/// reader's buffer — independent of file size, which matters when
/// the agent runs on a memory-budgeted device and asks for a small
/// window of a large file. A single huge line is still unbounded.
///
/// Output is byte-identical to the previous whole-file version
/// (`read_to_string`, `lines()`, skip/take, join, `\n[truncated]`
/// marker), including `limit = 0`, offset past end of file, a
/// trailing newline not creating a final empty line, and `\r\n`
/// endings. One behaviour change: invalid UTF-8 after the window
/// (including in the first line past it) no longer fails the read,
/// because those bytes are never decoded — the truncation check
/// only peeks whether any byte remains. Invalid UTF-8 in skipped
/// or taken lines still errors, as before.
async fn read_file_window(path: &std::path::Path, offset: usize, limit: usize) -> Result<String> {
    // Synchronous buffered reading on the blocking pool, like
    // `grep_scan_file`: per-line async reads would pay a blocking-pool
    // round trip every time the reader buffer refills.
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || read_file_window_blocking(&path, offset, limit)).await?
}

fn read_file_window_blocking(path: &std::path::Path, offset: usize, limit: usize) -> Result<String> {
    use std::io::{BufRead, BufReader};

    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();

    // Skip `offset - 1` lines. EOF here means the window starts
    // past the last line: empty output, no truncation marker.
    for _ in 0..offset.saturating_sub(1) {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Ok(String::new());
        }
    }

    let mut out = String::new();
    let mut taken = 0usize;
    while taken < limit {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break; // EOF inside the window: complete, not truncated.
        }
        // Match `str::lines`: strip a trailing `\n`, and a `\r`
        // only when it preceded that `\n`.
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') {
                line.pop();
            }
        }
        if taken > 0 {
            out.push('\n');
        }
        out.push_str(&line);
        taken += 1;
    }

    // Truncated iff a further line exists. Any remaining byte is
    // part of one (a lone `\n` is an empty line), so peek without
    // decoding or allocating the line. When EOF ended the take
    // loop the buffer is empty and this is false, as required.
    if taken == limit && !reader.fill_buf()?.is_empty() {
        out.push_str("\n[truncated]");
    }
    Ok(out)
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
        let offset = args["offset"].as_u64().unwrap_or(1).max(1) as usize;
        let limit = args["limit"].as_u64().unwrap_or(2000) as usize;
        read_file_window(&path, offset, limit).await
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

/// Streaming grep scan bounds. Per in-flight scan, retained memory is
/// one read chunk + the retained line prefix + a pattern-length tail +
/// at most `GREP_SCAN_HIT_BYTES_CAP` of hit strings (plus one hit),
/// independent of file size and line length. At the default
/// concurrency of 16 that is ~16 x (32 KiB + 64 KiB) = ~1.5 MiB worst case,
/// instead of 16 whole files (up to ~16 MB, ~64 MB at max
/// concurrency) plus unbounded hit strings when `max_results` is
/// large. VioletOS-shaped: a phone agent's tool memory must be
/// budgeted and attributable, not proportional to the file it reads.
const GREP_SCAN_CHUNK_BYTES: usize = 32_768;
const GREP_HIT_LINE_CHARS: usize = 200;
const GREP_SCAN_HIT_BYTES_CAP: usize = 64 * 1_024;

/// SWAR newline count: `matches('\n').count()` iterates per match,
/// which dominated absent-needle scans of line-dense files.
fn count_newlines(bytes: &[u8]) -> usize {
    fn word_count(word: u64) -> u32 {
        let x = word ^ 0x0a0a_0a0a_0a0a_0a0a;
        let found = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
        found.count_ones()
    }
    let mut count = 0usize;
    let mut chunks = bytes.chunks_exact(32);
    for chunk in &mut chunks {
        count += (word_count(u64::from_le_bytes(chunk[0..8].try_into().unwrap()))
            + word_count(u64::from_le_bytes(chunk[8..16].try_into().unwrap()))
            + word_count(u64::from_le_bytes(chunk[16..24].try_into().unwrap()))
            + word_count(u64::from_le_bytes(chunk[24..32].try_into().unwrap())))
            as usize;
    }
    let rest = chunks.remainder();
    let mut rest_chunks = rest.chunks_exact(8);
    for chunk in &mut rest_chunks {
        count += word_count(u64::from_le_bytes(chunk.try_into().unwrap())) as usize;
    }
    count
        + rest_chunks
            .remainder()
            .iter()
            .filter(|&&b| b == b'\n')
            .count()
}

/// Incremental line scanner with `str::lines()` semantics: lines split
/// on `\n` or `\r\n`, a lone `\r` is line content, a trailing newline
/// does not create an extra empty line. Only the first
/// `GREP_HIT_LINE_CHARS` chars of the current line are retained (that
/// is all a hit ever prints); match detection keeps a rolling tail of
/// `pattern.len() - 1` bytes so matches spanning chunk boundaries —
/// including inside one huge line — are still found.
struct GrepScanner {
    rel: String,
    pattern: String,
    limit: usize,
    hits: Vec<String>,
    hit_bytes: usize,
    /// A matching line was left uncollected (limit or hit-byte cap).
    more: bool,
    /// The hit-byte cap, specifically, stopped collection.
    capped: bool,
    /// No further line work needed; caller only validates UTF-8.
    saturated: bool,
    line_no: usize,
    prefix: String,
    prefix_chars: usize,
    matched: bool,
    line_pending: bool,
    held_cr: bool,
    tail: Vec<u8>,
}

impl GrepScanner {
    fn new(rel: String, pattern: String, limit: usize) -> Self {
        let matched = pattern.is_empty();
        Self {
            rel,
            pattern,
            limit,
            hits: Vec::new(),
            hit_bytes: 0,
            more: false,
            capped: false,
            saturated: false,
            line_no: 1,
            prefix: String::new(),
            prefix_chars: 0,
            matched,
            line_pending: false,
            held_cr: false,
            tail: Vec::new(),
        }
    }

    fn append_prefix(&mut self, seg: &str) {
        if self.prefix_chars >= GREP_HIT_LINE_CHARS {
            return;
        }
        let need = GREP_HIT_LINE_CHARS - self.prefix_chars;
        if seg.len() <= need && seg.is_ascii() {
            self.prefix.push_str(seg);
            self.prefix_chars += seg.len();
        } else {
            for ch in seg.chars().take(need) {
                self.prefix.push(ch);
                self.prefix_chars += 1;
            }
        }
    }

    fn update_tail(&mut self, seg: &str) {
        let keep = self.pattern.len().saturating_sub(1);
        if keep == 0 {
            return;
        }
        let bytes = seg.as_bytes();
        if bytes.len() >= keep {
            self.tail.clear();
            self.tail.extend_from_slice(&bytes[bytes.len() - keep..]);
        } else {
            self.tail.extend_from_slice(bytes);
            if self.tail.len() > keep {
                let excess = self.tail.len() - keep;
                self.tail.drain(..excess);
            }
        }
    }

    /// Append one line-content segment (no `\n`; a lone `\r` may be
    /// passed as its own segment).
    fn append_segment(&mut self, seg: &str) {
        if seg.is_empty() || self.saturated {
            return;
        }
        self.line_pending = true;
        if !self.matched {
            if seg.contains(&self.pattern) {
                self.matched = true;
            } else if !self.tail.is_empty() {
                // Match spanning the previous segment/chunk boundary:
                // pattern[..k] ends the tail, pattern[k..] starts seg.
                let pat = self.pattern.as_bytes();
                for k in 1..pat.len() {
                    if self.tail.ends_with(&pat[..k]) && seg.as_bytes().starts_with(&pat[k..]) {
                        self.matched = true;
                        break;
                    }
                }
            }
        }
        self.append_prefix(seg);
        self.update_tail(seg);
    }

    fn finalize_line(&mut self) {
        if self.matched && !self.saturated {
            if self.hits.len() >= self.limit {
                self.more = true;
                self.saturated = true;
            } else {
                let hit = format!("{}:{}: {}", self.rel, self.line_no, self.prefix);
                if !self.hits.is_empty() && self.hit_bytes + hit.len() > GREP_SCAN_HIT_BYTES_CAP {
                    self.more = true;
                    self.capped = true;
                    self.saturated = true;
                } else {
                    self.hit_bytes += hit.len();
                    self.hits.push(hit);
                }
            }
        }
        self.prefix.clear();
        self.prefix_chars = 0;
        self.tail.clear();
        self.matched = self.pattern.is_empty();
        self.line_pending = false;
        self.line_no += 1;
    }

    /// Fast path for a chunk containing no match: one substring scan
    /// per chunk (as the whole-file scan did per file) instead of one
    /// per line. Returns false when the chunk needs the slow path.
    fn feed_absent(&mut self, text: &str) -> bool {
        if self.pattern.is_empty() || self.held_cr || text.contains(&self.pattern) {
            return false;
        }
        // A match could still span tail -> chunk boundary.
        if !self.tail.is_empty() {
            let pat = self.pattern.as_bytes();
            for k in 1..pat.len() {
                if self.tail.ends_with(&pat[..k]) && text.as_bytes().starts_with(&pat[k..]) {
                    return false;
                }
            }
        }
        // A trailing `\r` is held until the next chunk decides
        // whether it was half of `\r\n` or lone line content.
        let (body, hold_cr) = match text.strip_suffix('\r') {
            Some(stripped) => (stripped, true),
            None => (text, false),
        };
        let newlines = count_newlines(body.as_bytes());
        if newlines == 0 {
            if !body.is_empty() {
                self.line_pending = true;
                self.append_prefix(body);
                self.update_tail(body);
            }
        } else {
            // Complete the current line with the segment before the
            // first newline; intermediate lines cannot match (the
            // pattern is absent from the whole chunk).
            let first_end = body.find('\n').unwrap();
            let first = &body[..first_end];
            let first = first.strip_suffix('\r').unwrap_or(first);
            if !first.is_empty() {
                self.line_pending = true;
                self.append_prefix(first);
            }
            self.finalize_line();
            self.line_no += newlines - 1;
            // New current line: segment after the last newline.
            let suffix = &body[body.rfind('\n').unwrap() + 1..];
            if !suffix.is_empty() {
                self.line_pending = true;
                self.append_prefix(suffix);
                self.update_tail(suffix);
            }
        }
        if hold_cr {
            self.held_cr = true;
            self.line_pending = true;
        }
        true
    }

    fn feed(&mut self, text: &str) {
        if self.saturated || text.is_empty() {
            return;
        }
        if self.feed_absent(text) {
            return;
        }
        let bytes = text.as_bytes();
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'\n' | b'\r' => {
                    if start < i {
                        if self.held_cr {
                            self.held_cr = false;
                            self.append_segment("\r");
                        }
                        self.append_segment(&text[start..i]);
                    }
                    if bytes[i] == b'\r' {
                        if self.held_cr {
                            self.append_segment("\r");
                        }
                        self.held_cr = true;
                        self.line_pending = true;
                    } else {
                        // `\r\n`: the held `\r` is terminator, not content.
                        self.held_cr = false;
                        self.finalize_line();
                        if self.saturated {
                            return;
                        }
                    }
                    i += 1;
                    start = i;
                }
                _ => i += 1,
            }
        }
        if start < bytes.len() {
            if self.held_cr {
                self.held_cr = false;
                self.append_segment("\r");
            }
            self.append_segment(&text[start..]);
        }
    }

    fn finish(mut self) -> (Vec<String>, bool, bool) {
        if self.held_cr {
            self.held_cr = false;
            self.append_segment("\r");
        }
        if self.line_pending {
            self.finalize_line();
        }
        (self.hits, self.more, self.capped)
    }
}

/// Stream-scan a reader in `chunk_bytes` reads with a reused buffer.
/// Semantics match the previous whole-file `read_to_string` scan
/// exactly, including the awkward parts: invalid UTF-8 anywhere in
/// the file (even after collected hits, even after the limit was
/// reached) discards all hits, as does a read error. That is why the
/// scan keeps validating UTF-8 to EOF after saturating instead of
/// returning early — bounded memory, unchanged behaviour.
/// Returns (hits, more_uncollected, hit_byte_cap_hit).
fn grep_scan_reader<R: std::io::Read>(
    mut reader: R,
    rel: String,
    pattern: String,
    limit: usize,
    chunk_bytes: usize,
) -> (Vec<String>, bool, bool) {
    let mut scanner = GrepScanner::new(rel, pattern, limit);
    let mut buf = vec![0u8; chunk_bytes.max(1)];
    // Bytes of an incomplete UTF-8 sequence at a chunk boundary.
    let mut pending: Vec<u8> = Vec::new();
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => return (Vec::new(), false, false),
        };
        if pending.is_empty() {
            match std::str::from_utf8(&buf[..n]) {
                Ok(text) => scanner.feed(text),
                Err(e) if e.error_len().is_some() => return (Vec::new(), false, false),
                Err(e) => {
                    let valid = e.valid_up_to();
                    // SAFETY of unwrap: valid_up_to is a char boundary
                    // prefix the validator already accepted.
                    scanner.feed(std::str::from_utf8(&buf[..valid]).unwrap());
                    pending.extend_from_slice(&buf[valid..n]);
                }
            }
        } else {
            pending.extend_from_slice(&buf[..n]);
            match std::str::from_utf8(&pending) {
                Ok(text) => {
                    // Feed a copy-free view, then clear for reuse. The
                    // borrow ends before clear because feed copies
                    // only bounded prefix/tail state.
                    let text = text.to_owned();
                    pending.clear();
                    scanner.feed(&text);
                }
                Err(e) if e.error_len().is_some() => return (Vec::new(), false, false),
                Err(e) => {
                    let valid = e.valid_up_to();
                    let text = std::str::from_utf8(&pending[..valid]).unwrap().to_owned();
                    pending.drain(..valid);
                    scanner.feed(&text);
                }
            }
        }
    }
    if !pending.is_empty() {
        return (Vec::new(), false, false); // truncated UTF-8 at EOF
    }
    scanner.finish()
}

/// Scan one file for `pattern`, collecting at most `limit` hit lines.
/// Returns the hits, whether further matching lines were left
/// uncollected, and whether the per-file hit-byte cap stopped
/// collection. Non-UTF8/unreadable files yield no hits. Memory per
/// scan is bounded (see `GREP_SCAN_CHUNK_BYTES`), not file-sized.
fn grep_scan_file(
    path: std::path::PathBuf,
    rel: String,
    pattern: String,
    limit: usize,
) -> (Vec<String>, bool, bool) {
    let Ok(file) = std::fs::File::open(&path) else {
        return (Vec::new(), false, false); // unreadable
    };
    grep_scan_reader(file, rel, pattern, limit, GREP_SCAN_CHUNK_BYTES)
}

struct Grep;
#[async_trait]
impl Tool for Grep {
    fn name(&self) -> &'static str {
        "grep"
    }
    fn description(&self) -> &'static str {
        "Search files under the workspace for a literal string. Returns matching lines with path:line. Skips .git/target/node_modules subdirectories (pass an explicit path to search them), streams each file with bounded memory, and stops after scanning max_bytes total (default 16 MB), reporting truncation when it does."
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
        let mut pending: std::collections::BTreeMap<usize, (Vec<String>, bool, bool)> =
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
            while let Some((file_hits, more_in_file, hit_capped)) = pending.remove(&fold_seq) {
                if hit_capped && truncated.is_none() {
                    truncated = Some(format!(
                        "[truncated: per-file grep hit cap ({} bytes) reached; results may be incomplete — narrow `path`]",
                        GREP_SCAN_HIT_BYTES_CAP
                    ));
                }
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
                        || pending.values().any(|(h, _, _)| !h.is_empty());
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

    /// The pre-streaming whole-file implementation, kept as the
    /// equivalence oracle (and A/B bench baseline).
    fn read_file_window_old(text: &str, offset: usize, limit: usize) -> String {
        let lines: Vec<&str> = text.lines().collect();
        let slice = lines
            .iter()
            .skip(offset - 1)
            .take(limit)
            .copied()
            .collect::<Vec<_>>()
            .join("\n");
        let truncated = lines.len() > offset - 1 + limit;
        format!("{slice}{}", if truncated { "\n[truncated]" } else { "" })
    }

    #[tokio::test]
    async fn read_file_window_matches_whole_file_oracle() {
        let contents = [
            "",
            "a",
            "a\n",
            "a\nb\nc",
            "a\nb\nc\n",
            "a\n\nc\n",
            "\n",
            "\n\n",
            "a\r\nb\r\n",
            "a\r\nb",
            "a\rb\n",
            "a\r",
            "\r\n",
            "one\ntwo\nthree\nfour\nfive\n",
        ];
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("f.txt");
        for text in contents {
            std::fs::write(&path, text).unwrap();
            for offset in [1usize, 2, 3, 5, 6, 100] {
                for limit in [0usize, 1, 2, 3, 2000] {
                    let got = read_file_window(&path, offset, limit).await.unwrap();
                    let want = read_file_window_old(text, offset, limit);
                    assert_eq!(got, want, "text={text:?} offset={offset} limit={limit}");
                }
            }
        }
    }

    #[tokio::test]
    async fn read_file_invalid_utf8_after_window_no_longer_fails() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("f.bin");
        // Invalid UTF-8 in the first line past the window: the old
        // whole-file read failed; streaming never decodes it.
        std::fs::write(&path, b"a\nb\n\xff\xfe\n").unwrap();
        assert_eq!(
            read_file_window(&path, 1, 2).await.unwrap(),
            "a\nb\n[truncated]"
        );
        assert_eq!(
            read_file_window(&path, 1, 1).await.unwrap(),
            "a\n[truncated]"
        );
        // Invalid UTF-8 inside the window (taken or skipped) still errors.
        assert!(read_file_window(&path, 1, 3).await.is_err());
        assert!(read_file_window(&path, 3, 1).await.is_err());
        assert!(read_file_window(&path, 4, 1).await.is_err());
    }

    #[tokio::test]
    async fn read_file_tool_defaults_and_window() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("f.txt"), "one\ntwo\nthree\n").unwrap();
        let ws = Workspace::new(tmp.path()).unwrap();
        let out = dispatch(&ctx(&ws), "read_file", &json!({"path": "f.txt"}))
            .await
            .unwrap();
        assert_eq!(out, "one\ntwo\nthree");
        let out = dispatch(
            &ctx(&ws),
            "read_file",
            &json!({"path": "f.txt", "offset": 2, "limit": 1}),
        )
        .await
        .unwrap();
        assert_eq!(out, "two\n[truncated]");
    }

    /// Large file (200,000 lines, ~10 MB): small window at the top
    /// (offset=1, limit=20 — the Violet Agent shape: peek at a big
    /// file on a memory-budgeted device), small window deep in the
    /// file (offset=199,981, limit=20 — must stream past the rest),
    /// and a full read (limit=200,000). Interleaves the old
    /// whole-file replica with the streaming version, alternating
    /// order per trial, so VM contention hits both. Run:
    /// cargo test --release -p kunai-core read_file_bench -- --ignored --nocapture --test-threads=1
    #[tokio::test]
    #[ignore]
    async fn read_file_bench() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("big.txt");
        let mut body = String::new();
        for i in 0..200_000 {
            body.push_str(&format!("line {i:06} fn example() {{ compute(42) }}\n"));
        }
        std::fs::write(&path, &body).unwrap();
        println!("file bytes: {}", body.len());
        for (label, offset, limit) in [
            ("window-top", 1usize, 20usize),
            ("window-deep", 199_981, 20),
            ("full", 1, 200_000),
        ] {
            // Warm page cache; also assert both agree before timing.
            let text = std::fs::read_to_string(&path).unwrap();
            let want = read_file_window_old(&text, offset, limit);
            let got = read_file_window(&path, offset, limit).await.unwrap();
            assert_eq!(got, want, "{label}");
            for trial in 0..9 {
                let order: [&str; 2] = if trial % 2 == 0 {
                    ["old", "new"]
                } else {
                    ["new", "old"]
                };
                for which in order {
                    let t0 = std::time::Instant::now();
                    let out = if which == "old" {
                        let text = std::fs::read_to_string(&path).unwrap();
                        read_file_window_old(&text, offset, limit)
                    } else {
                        read_file_window(&path, offset, limit).await.unwrap()
                    };
                    assert_eq!(out.len(), want.len());
                    println!(
                        "trial {trial} {label} {which}: {:.3}ms",
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
            }
        }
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

    /// The pre-streaming whole-file scan, kept as the equivalence
    /// oracle (minus the new hit-byte cap, which oracle cases stay
    /// under by using small limits).
    fn grep_scan_oracle(
        bytes: &[u8],
        rel: &str,
        pattern: &str,
        limit: usize,
    ) -> (Vec<String>, bool) {
        let Ok(text) = std::str::from_utf8(bytes) else {
            return (Vec::new(), false);
        };
        if !text.contains(pattern) {
            return (Vec::new(), false);
        }
        let mut hits = Vec::new();
        for (i, line) in text.lines().enumerate() {
            if line.contains(pattern) {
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

    #[test]
    fn grep_streaming_scan_matches_whole_file_oracle() {
        let huge_line = format!("{} needle tail\nsecond needle\n", "x".repeat(5_000));
        let long_unicode = format!("{} needle\n", "é".repeat(300));
        let contents: Vec<&[u8]> = vec![
            b"",
            b"\n",
            b"needle",
            b"needle\n",
            b"a needle b\nno match\nneedle again\n",
            b"needle\r\nplain\r\nneedle\r\n",
            b"lone\rneedle\rmore\n",
            b"trailing cr needle\r",
            b"\r\n\r\nneedle\n\n",
            b"needle\xff invalid after hit\n",
            b"valid needle\n\xc3\x28 invalid\n",
            "café needle ☃\nplain\n".as_bytes(),
            huge_line.as_bytes(),
            long_unicode.as_bytes(),
            b"aaaa needle aaaa\n",
            b"no trailing newline needle",
        ];
        for bytes in contents {
            for pattern in ["needle", "", "\r", "a\rb", "needle\nx", "é", "absent"] {
                for limit in [0usize, 1, 2, 50] {
                    let expected = grep_scan_oracle(bytes, "f.rs", pattern, limit);
                    for chunk in [1usize, 2, 3, 7, 64, GREP_SCAN_CHUNK_BYTES] {
                        let (hits, more, capped) = grep_scan_reader(
                            std::io::Cursor::new(bytes.to_vec()),
                            "f.rs".into(),
                            pattern.into(),
                            limit,
                            chunk,
                        );
                        assert!(!capped, "oracle cases stay under the hit cap");
                        assert_eq!(
                            (hits, more),
                            expected,
                            "bytes={bytes:?} pattern={pattern:?} limit={limit} chunk={chunk}"
                        );
                    }
                }
            }
        }
        // Truncated UTF-8 at EOF discards hits, like read_to_string.
        let (hits, more, _) = grep_scan_reader(
            std::io::Cursor::new(b"needle\n\xc3".to_vec()),
            "f.rs".into(),
            "needle".into(),
            50,
            3,
        );
        assert!(hits.is_empty() && !more);
    }

    #[test]
    fn grep_streaming_scan_caps_retained_hit_bytes() {
        // 5,000 matching lines, huge limit: retained hits must stop
        // at the byte cap (plus at most one hit), and say so.
        let body = "needle xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\n".repeat(5_000);
        let (hits, more, capped) = grep_scan_reader(
            std::io::Cursor::new(body.into_bytes()),
            "f.rs".into(),
            "needle".into(),
            usize::MAX,
            GREP_SCAN_CHUNK_BYTES,
        );
        assert!(more && capped);
        let retained: usize = hits.iter().map(|h| h.len()).sum();
        assert!(
            retained <= GREP_SCAN_HIT_BYTES_CAP + 256,
            "retained={retained} hits={}",
            hits.len()
        );
        assert!(hits.len() < 5_000);
    }

    /// Direct per-file scan cost, sequential (no dispatch/concurrency):
    /// absent needle in many small files vs few near-cap large files vs
    /// one huge single line. This is the shape a streaming/bounded scan
    /// must not regress. Run:
    /// cargo test --release -p kunai-core grep_scan_bench -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn grep_scan_bench() {
        let tmp = tempfile::tempdir().unwrap();
        let small_body = "fn example() { let x = compute_something(42); }\n".repeat(80);
        let mut small = Vec::new();
        for f in 0..2_000 {
            let p = tmp.path().join(format!("s{f}.rs"));
            std::fs::write(&p, &small_body).unwrap();
            small.push(p);
        }
        let large_body = "fn example() { let x = compute_something(42); }\n".repeat(19_000);
        let mut large = Vec::new();
        for f in 0..32 {
            let p = tmp.path().join(format!("l{f}.rs"));
            std::fs::write(&p, &large_body).unwrap();
            large.push(p);
        }
        let mut large_hit = Vec::new();
        for f in 0..32 {
            let p = tmp.path().join(format!("h{f}.rs"));
            std::fs::write(&p, format!("{large_body}let needle = 1;\n")).unwrap();
            large_hit.push(p);
        }
        let huge_line = tmp.path().join("huge.rs");
        std::fs::write(&huge_line, format!("{} needle\n", "x".repeat(950_000))).unwrap();

        let huge_files = vec![huge_line; 32];
        // Interleave the old whole-file scan and the streaming scan,
        // alternating order per trial, so VM contention hits both.
        let run_old = |files: &[std::path::PathBuf], pattern: &str| -> usize {
            let mut hits = 0usize;
            for p in files {
                let Ok(text) = std::fs::read_to_string(p) else {
                    continue;
                };
                if !text.contains(pattern) {
                    continue;
                }
                for line in text.lines() {
                    if line.contains(pattern) {
                        hits += 1;
                        if hits >= 50 * files.len() {
                            break;
                        }
                    }
                }
            }
            hits
        };
        let run_new = |files: &[std::path::PathBuf], pattern: &str| -> usize {
            let mut hits = 0usize;
            for p in files {
                let (h, _, _) = grep_scan_file(p.clone(), "f.rs".into(), pattern.into(), 50);
                hits += h.len();
            }
            hits
        };
        for trial in 0..7 {
            for (label, files, pattern) in [
                ("small-absent", &small, "needle_absent_xyz"),
                ("large-absent", &large, "needle_absent_xyz"),
                ("large-hit-end", &large_hit, "needle"),
                ("huge-line-hit", &huge_files, "needle"),
            ] {
                let order: [&str; 2] = if trial % 2 == 0 {
                    ["whole", "stream"]
                } else {
                    ["stream", "whole"]
                };
                for mode in order {
                    let t0 = std::time::Instant::now();
                    let hits = if mode == "whole" {
                        run_old(files, pattern)
                    } else {
                        run_new(files, pattern)
                    };
                    println!(
                        "trial {trial} {label} {mode}: {:.1}ms hits={hits}",
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
            }
        }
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
