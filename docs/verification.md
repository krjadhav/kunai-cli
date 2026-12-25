# Verified execution policy for Kunai

Kunai's agent loop has an execution-policy kernel between the model and every
side effect. The LLM proposes actions; the kernel decides. This document
records what the kernel guarantees, what is formally proved, what is tested,
and what is trusted.

## Architecture

`crates/kunai-policy` is a pure, synchronous, zero-IO Rust crate. All policy
state — lifecycle, budget, circuit breakers, permissions, approvals,
scheduler (dependencies + loop detection) — lives in one struct, and the only
mutator is `Kernel::handle(event) -> KernelResponse`. Decisions and
executions are separate: a response carries a `Verdict` and, only on
admission, an `Effect`. Async drivers (`kunai-core` for CLI/GPUI,
`kunai-temporal` for durable workflows) execute effects and report outcomes
back as events. The kernel is deterministic: no clock reads (time arrives as
`Heartbeat` events), no randomness, no hash maps, no panics, no IO. Temporal
runs the kernel inside the workflow, so its history replays decisions too.

The in-process driver persists every event to a journal
(`.kunai/sessions/<id>/policy_journal.jsonl`) before applying it; crash
recovery is `replay(journal)`. Idempotent actions in flight at a crash are
re-planned via `reconcile()`; non-idempotent ones (bash) are marked
`UnknownOutcome` and never re-run.

## Guarantees

G1. **Bounded execution (budget).** Turns, provider requests, tool calls,
    retries, and wall-clock are one budget, charged through one function.
    Once any resource is exhausted, no action of any kind is admitted, and
    the run stops with reason `budget exhausted`. Formally proved at the
    primitive level (`charge_le`, `charge_ok` in `verif/KunaiPolicy/Proofs.lean`);
    the kernel-level consequence (exhaustion halts admission) is covered by
    the trace tests below.

G2. **Terminal closure.** `Completed`, `Failed`, and `Cancelled` have no
    outgoing transitions; every event in a terminal state is a no-op that
    emits no verdicts and no effects. Property-tested on every event (T2).

G3. **The kernel controls execution.** Responses contain effects exactly
    when the verdict is `Approved` or `Retry`; `Denied`, `Deferred`,
    `RequireApproval`, and `RejectedLoop` never carry effects, so no denied
    action can execute. Property-tested on every event (T3/T4).

G4. **Approval integrity.** Approvals bind (nonce, action id, fingerprint)
    and are single-use; a decision with a wrong nonce, id, or fingerprint is
    denied and consumes nothing. Unit- and property-tested (including
    replay/forgery attempts).

G5. **Typed failure handling.** Outcomes are classified
    (`Transient/Timeout/PermissionDenied/ResourceExhausted/InvalidInput/
    Permanent/UnknownOutcome`); only transient/timeout failures of
    idempotent actions are retried, bounded by per-action attempt limits and
    the retry budget. Non-idempotent tools (bash) are never retried and
    never re-run after a crash. Unit- and property-tested.

G6. **Mandatory completion.** A run cannot end while any action is
    unresolved; the terminal transition requires an empty open set, and the
    stop reason is honest (`finished` only after a `finish` action completed
    successfully). Unit- and property-tested (T6).

G7. **Replay safety.** `replay(events)` reconstructs the exact decision
    state (same-state equality with the live kernel is asserted at random
    checkpoints and at the end of every trace, T5), and replays compose
    (`replay(prefix + [e]) == handle(replay(prefix), e)` by construction of
    `replay`).

G8. **Loop and dependency control.** The N+1-th identical (tool, arguments)
    proposal in a run is rejected; an action is deferred until every
    declared dependency completed successfully. Unit- and property-tested.

G9. **Circuit breakers.** A resource that fails consecutively beyond its
    threshold rejects all requests (no effects) until a cooldown elapses;
    a half-open window admits exactly one probe. Unit- and property-tested.

G10. **Pre-boot capability grant.** When a run specifies a `CapGrant`, a
    tool proposal outside the grant is denied with
    `CapabilityNotGranted` and no effect, regardless of what the
    permission allow-list says. Per-tool quotas (`ToolCap.max_calls`) cap
    the number of admissions for that tool before the global budget
    kicks in; exhausting a quota denies with `CapabilityQuotaExhausted`.
    Provider requests bypass the grant (they are harness-level) and
    remain governed by budget and circuit. Unit- and property-tested at
    `crates/kunai-policy/tests/kernel.rs::capability_*`; the pre-boot
    story is that the grant is fixed at `Kernel::new` and never grows
    during a run, so an auditor can enumerate the whole team's
    capabilities before any event is handled.

## Verification layers

- **Formal proofs (Lean 4).** The production kernel is mechanically
  translated with Charon → Aeneas (`scripts/verify-kernel.sh`) and proved
  in `verif/KunaiPolicy/`. The proofs are about the extracted production
  functions — there is no separate reference model. Currently proved:
  - the unified-budget monotonicity and exact-charge invariants (G1 at
    the `Budget.charge` level), in `Proofs.lean`;
  - the structural characterisation of the terminal-status predicate
    (`AgentStatus.is_terminal` is total, recognises exactly the three
    terminal tags, and lifts from status to kernel), in `Invariants.lean`.
    These are the per-step lemmas every `handle`-level terminal-closure
    argument reduces to.

  `lake build` in `verif/` type-checks the extracted code and all proofs;
  CI enforces it. There are no `sorry`s.

- **Property-based trace tests.** `crates/kunai-policy/tests/trace.rs`
  generates seeded pseudo-random event traces (fixed seed, reproducible) and
  asserts after every event: budget monotonicity (T1), terminal closure
  (T2), effects-only-on-admission (T3/T4), replay equivalence (T5), and stop
  honesty (T6), over tens of thousands of events. These are tests, not
  proofs; the gap to kernel-level theorems is documented, not hidden.

- **Unit and integration tests.** `crates/kunai-policy/tests/kernel.rs`
  (lifecycle, budgets, circuits, approvals, loops, dependencies, retries,
  suspension, cancellation, replay, reconciliation),
  `crates/kunai-policy/tests/concurrency.rs` (serialized decisions equal
  journal replay), `crates/kunai-core/tests/policy_recovery.rs` (crash
  recovery, no-rerun of bash, honest stop reasons, journal replay to a
  terminal state), and the pre-existing agent-loop and provider tests.

## Trusted assumptions

1. **Translation faithfulness.** Charon/Aeneas correctly translate the used
   Rust subset (pure functions over enums/structs/Vec, explicit loops,
   saturating arithmetic). The subset excludes panics, IO, threads, floats.
2. **`loop` primitive.** Aeneas's `partial_fixpoint` loop combinator is a
   trusted primitive of the framework.
3. **Driver honesty.** Drivers execute exactly the emitted effects and
   report every outcome; at-least-once reporting is safe (outcomes are
   idempotent, effects are idempotent-classified, redelivery of mutations is
   content-idempotent for write/edit tools).
4. **Monotonic clock.** Heartbeat timestamps come from one monotonic clock
   per run (in-process: an `Instant`; Temporal: a logical clock of one
   virtual minute per turn). Retrograde beats are ignored.
5. **Tool idempotency declarations.** `write_file`/`edit_file` are
   content-idempotent; `bash` is declared non-idempotent and handled as such.
6. **Fmt axioms.** The `FunsExternal` axioms (Rust `core::fmt`) only
   type-check derived `Debug` impls; no proved or executed path calls them.
7. **Journal durability.** Journal appends are flushed before application;
   durability against power loss (fsync/OS crash semantics) is out of scope.

## Limitations

- Kernel-level invariants G2–G10 are property-tested, not yet proved; the
  formal campaign currently covers the budget primitive and the terminal
  predicate's structural lemmas. `verif/` is built so the remaining
  handler specs can be added without restructuring.
- The pre-boot `CapGrant` type is new in v0.7.0 and the committed
  `verif/KunaiPolicy/*` extraction still reflects the pre-cap config
  shape; re-running `scripts/verify-kernel.sh` regenerates the extracted
  surface once Charon + Aeneas binaries are on `PATH`. The Rust-level
  cap invariants (ungranted tools emit no effect, quota exhaustion
  denies distinctly from budget) are covered by the new tests in
  `tests/kernel.rs` and by the trace test's "effects-only-on-admission"
  invariant, which stays green with caps enabled.
- Approvals guarantee *binding and single-use*, not judgement: an approver
  can always grant an action.
- Permissions catch mistakes, not malice: an agent with bash enabled runs
  with the harness's privileges (as before; see the README).
- Crash recovery resumes the *decision state*; resuming the conversation
  transcript across processes is a front-end concern not yet implemented.
- The kernel never parses tool arguments (by design); loop detection treats
  them as opaque bytes, so semantically-equal but textually-different
  arguments count as different actions.

## Reproducing

```sh
# Rust tests (unit, property, concurrency, recovery, integration)
cargo test -p kunai-policy -p kunai-core

# Regenerate the Lean model from the production kernel and build the proofs
./scripts/fetch-aeneas.sh        # pinned Aeneas Lean library
./scripts/verify-kernel.sh       # needs charon + aeneas binaries on PATH
cd verif && lake build           # type-checks extracted code + proofs
```
