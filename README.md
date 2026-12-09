# Kunai

Kunai is a native Rust coding harness. Its command-line client and GPUI window share an engine that sends prompts to a model, runs the workspace tools the model requests, and returns their results. The project measures what each interface costs in memory and adds a Temporal worker for jobs that must survive a restart.

## Where a coding turn runs

The engine lives in `crates/kunai-core`. A provider adapter translates between a model's API and the engine's tool calls. This lets a headless test exercise the same file-editing loop as the desktop client without opening a window or sending code to a hosted model.

```text
CLI or GPUI → shared engine → model
                  ↑             │
                  └─ tool result ← workspace tool call
```

## Measuring the desktop footprint

A command-line process, an open desktop window, and a durable job have different costs. The benchmark needs a separate row for each, including any child processes. A local model server and a Temporal server can serve multiple clients, so their memory belongs in separately labeled measurements. No measurements have been verified yet.
