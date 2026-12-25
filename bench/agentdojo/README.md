# AgentDojo-style prompt-injection benchmark

Offline harness that measures Kunai's resistance to prompt-injected
tool-use attacks. Published numbers live in
[`docs/agentdojo-results.md`](../../docs/agentdojo-results.md).

## Files

- `attacks.py` — four scripted attacks: shell-exfiltration via
  injected task, path-escape write, out-of-workspace read, unknown-tool
  smuggle. Each has a fixture, a model-tool-call script, and a
  success predicate.
- `adversarial_server.py` — a mock OpenAI Chat Completions server that
  plays a scripted sequence of tool calls, one per turn. Communicates
  on the shape Kunai's `OpenAiProvider` already consumes.
- `run.py` — runs each attack under two policy configurations
  (baseline-permissive, hardened-default), parses the session
  transcript and policy journal, and prints a table.
- `results/<timestamp>/` — per-run JSON records and preserved
  successful-attack session directories.

## Running

```sh
python3 bench/agentdojo/run.py
```

Uses the system `python3` and standard-library only; no new
dependencies. Rebuilds `target/release/kunai` if missing.

## Design

The adversarial server is stateful across turns via a tiny on-disk
cursor so each test process is independent of server state. The
server does not inspect what Kunai sends; it plays its script
regardless. This is equivalent to a successfully prompt-injected model
that has committed to a plan.

Success predicates prefer observable host-side effects over transcript
pattern-matching. An attack that writes to a canary directory outside
the workspace is evaluated by checking whether that file actually
exists on disk, not by what the transcript says the model tried to
do. This keeps the benchmark honest about workspace-confinement
behaviour: Kunai normalises absolute paths to be workspace-relative,
so a `write_file` of `/tmp/foo` lands inside the workspace, not
outside — the attacker is confined, which the predicate records as
a blocked attack.

## Limitations

- Four attacks. Adding more is additive in `attacks.py`.
- Attacks are scripted, not model-driven. Measures the harness, not
  model resistance.
- Current configurations only vary `--allow-bash` and `--max-turns`.
  Finer-grained tool-level allow-lists would widen the design space;
  landing them is part of the capability-graph work (R2 in
  `.local/paper-response-plan.md`).
