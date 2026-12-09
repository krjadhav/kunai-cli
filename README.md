# Kunai

Kunai is a native Rust coding harness: one engine that speaks the OpenAI Chat Completions API and Anthropic's Messages API, local or remote, and drives a workspace through a tool loop. Three front-ends share that engine: a headless CLI (`kunai`), a native GPUI window (`kunai-gpui`), and durable sessions that run as Temporal workflows (`kunai-workflow`) and survive a crash mid-task. A benchmark suite measures what each interface costs in memory next to Claude Code, Codex, OpenCode, Pi, and Cursor.

## Status

What is implemented and verified today:

- **Engine** (`crates/kunai-core`): provider trait, tool loop, workspace tools, session transcripts. 12 unit/integration tests pass, including workspace-escape attempts through relative paths and symlinked parent directories.
- **Providers**: OpenAI-compatible and Anthropic Messages APIs, local or remote. Both verified end-to-end against a local Ollama server (`gemma4:e2b`) — real model, real tool calls, real file edits, zero paid API credits. Transient failures (network, 429, 5xx) retry with backoff; client errors (4xx) fail fast so a bad key is never retried.
- **Headless CLI** (`kunai`): runs the full loop in a terminal, over ssh, or in the background. Verified with the built-in scripted provider and with the live local model.
- **Durable sessions** (`kunai-workflow`): Temporal workflows where the conversation transcript *is* the workflow state. Tool mutations are redelivery-safe; provider credentials never appear in workflow history. Builds; live verification on a local Temporal dev server is in progress.
- **GPUI window** (`kunai-gpui`): in progress.

Memory measurements: **pending** — the benchmark runner and release binaries are being prepared; numbers land in [Benchmarks](#benchmarks) once collected.

## Quick start

Run the scripted demo (no network, deterministic):

```sh
cargo run -p kunai-cli -- --root /tmp/demo --provider stub --script-demo \
  --prompt "explore and create a hello module"
```

Point the same binary at a local model server (Ollama, llama.cpp, vLLM, LiteLLM):

```sh
ollama serve &
cargo run -p kunai-cli -- --root . --provider openai \
  --base-url http://localhost:11434/v1 --model gemma4:e2b \
  --prompt "read main.rs and fix the failing test" --allow-bash
```

Or at Anthropic — remote, or any Messages-API-compatible endpoint:

```sh
export ANTHROPIC_API_KEY=...
cargo run -p kunai-cli -- --root . --provider anthropic \
  --model claude-sonnet-4-5 --prompt "add error handling to the parser"
```

Run a durable session on a local Temporal dev server, then watch its live state:

```sh
temporal server start-dev --namespace kunai &
cargo run -p kunai-temporal -- run --root /tmp/demo --script-demo \
  --prompt "create hello.rs"                       # blocks until done
cargo run -p kunai-temporal -- serve --port 8787   # http://127.0.0.1:8787
```

## Where a coding turn runs

Every front-end embeds the same engine. A provider adapter translates between the model's API and the engine's tool calls, so a headless test exercises the same file-editing loop as the desktop client — without opening a window or sending code to a hosted model.

```text
┌─────────┐   prompt    ┌──────────────────────┐   tools schema   ┌──────────┐
│  human  │ ──────────▶ │       engine         │ ───────────────▶ │  model   │
└─────────┘             │  crates/kunai-core   │                  │ local or │
     ▲                  │                      │ ◀─────────────── │  remote  │
     │ transcript       │  loop:               │   reply + tool   └──────────┘
┌────┴─────┐            │   1. send transcript │        calls
│ CLI/GPUI │            │   2. run each tool   │        │
│ Temporal │            │   3. feed results    │        ▼
└──────────┘            │     back, repeat     │   ┌────────────────────┐
                        └──────────────────────┘   │ read / write /edit │
                              ▲                    │ list / grep / bash │
                              └────────────────────│ finish             │
                                                 └────────────────────┘
```

The tool loop keeps plowing through errors: a failed tool call becomes an error result the model can see and recover from, not a crash.

## Providers

Two API shapes, each usable local or remote:

| Provider kind | API | Local example | Remote example |
|---|---|---|---|
| `openai` | Chat Completions + tools | `http://localhost:11434/v1` (Ollama) | `https://api.openai.com/v1` |
| `anthropic` | Messages + tool use | `http://localhost:11434` (Ollama) | `https://api.anthropic.com` |

Two provider quirks are handled because real servers produce them: Ollama sometimes returns tool-call `arguments` as a decoded object instead of a JSON string, and reasoning models may put text in `reasoning`/`reasoning_content` while leaving `content` empty. Both are normalized before the loop sees them.

## Workspace boundary

Every file tool resolves paths against the session root:

- Relative paths stay inside the root; `..` that would escape is rejected.
- Absolute paths are interpreted relative to the root.
- Reads canonicalize the target so a symlink inside the root cannot smuggle a read outside.
- Writes canonicalize the deepest existing ancestor, so a symlinked *directory* cannot redirect a write outside either.
- `bash` bypasses all of this by design and is off unless you pass `--allow-bash`. Run sessions with a root you can afford to lose.

## Durable sessions on Temporal

`kunai-workflow` runs a coding session as a `kunai_session` workflow. The transcript lives in the workflow, so a worker crash loses nothing — replay rebuilds state from history and the next activity picks up where the last completed one ended.

```text
kunai_session workflow (state: messages, turn count, tool log)
  │
  ├─ activity provider_turn ──▶ worker env: pinned KUNAI_BASE_URL + key
  │     input: transcript so far        (recorded in history; no secrets)
  │     output: reply + tool calls
  │
  └─ activity run_tool (one per call, stable id kunai-t{N}-tool-{i})
        input: tool name + arguments    (recorded in history)
        output: result                  (idempotent under redelivery)
```

Three properties matter and each is handled explicitly:

**Replay safety.** Workflow code is deterministic: no clocks, no randomness, no I/O. All nondeterminism lives in activities, and every activity output is recorded in history, so replay reconstructs the transcript exactly.

**Credentials never enter history.** `ProviderConfig` has no `api_key` field. Keys are resolved from the *worker's* environment at activity execution time, and only sent to the worker-pinned endpoint: `KUNAI_PROVIDER` and `KUNAI_BASE_URL` fix which provider and host a worker serves, and an activity whose configured `base_url` does not match the pinned endpoint fails closed. A recorded workflow payload cannot redirect a worker's key to another host. The provider-specific fallback (`OPENAI_API_KEY` vs `ANTHROPIC_API_KEY`) is selected by the pinned kind, never by payload.

**At-least-once delivery.** Temporal can redeliver an activity whose response was lost. Tool activities handle this explicitly:

- `read_file`, `list_dir`, `grep` — read-only, redelivery is harmless.
- `write_file` — redelivery detects identical content and returns `unchanged` instead of rewriting.
- `edit_file` — redelivery detects `old` absent and `new` present and returns `already applied`.
- `bash` — **not idempotent and never will be.** The workflow gives tool activities a one-attempt retry policy, so a failed or ambiguous command is reported to the model (which can adapt) rather than silently re-executed. Even so, if a `bash` activity completes but its response is lost, the command *will* run twice. Treat session roots as disposable, and keep `bash` off for anything you cannot re-run.

Known limitation: idempotency is content-based and per-file. Two different sessions editing the same file concurrently can still interleave; Temporal serializes one workflow's own activities, not across workflows.

The visualization server (`kunai-workflow serve`) polls the real Temporal server: it lists `kunai_session` executions, queries each workflow's live state — status, turn counts, the tool log, and the transcript itself — and renders it as an auto-refreshing page. What you see is the workflow's actual durable state, not a side cache.

![Durable session state rendered by `kunai-workflow serve`](docs/durable-sessions.png)

## Benchmarks

Goal: a reproducible, comparable workload run in isolated processes against release binaries, measuring peak and steady-state RSS with client and server memory reported separately (local model servers and Temporal serve many clients; their footprint gets its own labeled row).

Status: **measurements pending** — the runner and release builds are in flight. Numbers, methodology, and limitations will appear here.

Planned comparators: Claude Code, Codex CLI, OpenCode, Pi, Cursor — against `kunai` headless and `kunai-gpui`. Paid APIs will not be touched; agents that cannot run a comparable local workload will be measured at their closest free equivalent (startup/idle footprint) and labeled as such.

## Development

```sh
cargo test --workspace          # engine unit + integration tests
cargo build --release           # optimized binaries in target/release/
```

Binaries: `kunai` (headless engine), `kunai-gpui` (native window), `kunai-workflow` (durable sessions + visualization). Layout: `crates/kunai-core` (engine), `crates/kunai-cli`, `crates/kunai-gpui`, `crates/kunai-temporal`.
