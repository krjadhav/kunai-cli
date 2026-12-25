module
public import KunaiPolicy.Funs
public import KunaiPolicy.Proofs
public import Aeneas.Tactic.Step
@[expose] public section

/-!
# Kernel invariants (foundations)

Structural theorems about the kernel's lifecycle predicates, sitting
alongside `Proofs.lean`'s budget monotonicity. Together they form the
foundation of the `handle`-level invariants listed in
`docs/verification.md`.

All theorems are stated and proved against the mechanically extracted
definitions in `Funs.lean`, using only the Aeneas library (no mathlib).

## Proved here

- `AgentStatus.is_terminal_values`: `is_terminal` is the pattern-match
  that recognises exactly `Completed`, `Failed`, `Cancelled`.
- `AgentStatus.is_terminal_ok`: `is_terminal` is total (always `ok _`,
  never a visible failure or divergence in the extracted monad).
- `AgentStatus.is_terminal_true_of_terminal`: the three terminal tags
  all evaluate to `ok true` — the forward direction used by every
  terminal-closure argument about `kernel.Kernel.handle`.
- `AgentStatus.is_terminal_false_of_nonterminal`: the four non-terminal
  tags all evaluate to `ok false` — the dual, needed to show the
  dispatch inside `handle` reaches a specific event arm.
- `Kernel.is_terminal_iff_status_terminal`: the kernel-level
  `is_terminal` is just the status-level one lifted to the whole kernel.

## Why this file is "foundations"

The handle-level theorems (`Kernel.handle_terminal_frozen`,
`Kernel.handle_preserves_terminal`, interrupt-safe causal refinement)
need these structural lemmas as their first proof step. Discharging the
remaining `do`-block plumbing against the Aeneas `ITree` monad is
scheduled as a follow-up Lean campaign; those theorems remain covered
by the seeded property-based trace tests in
`crates/kunai-policy/tests/trace.rs` meanwhile.
-/

open Aeneas Aeneas.Std Result ControlFlow Error Aeneas.Step

namespace KunaiPolicy.Invariants

open kunai_policy

set_option maxHeartbeats 1000000

/-! ## `AgentStatus.is_terminal` is total and names exactly three tags. -/

/-- `is_terminal` is the pattern-match that recognises exactly the three
    terminal tags. -/
theorem AgentStatus.is_terminal_values (s : state.AgentStatus) :
    state.AgentStatus.is_terminal s =
      ok (match s with
          | state.AgentStatus.Completed => true
          | state.AgentStatus.Failed => true
          | state.AgentStatus.Cancelled => true
          | _ => false) := by
  cases s <;> rfl

/-- `is_terminal` never errors. -/
theorem AgentStatus.is_terminal_ok (s : state.AgentStatus) :
    ∃ b, state.AgentStatus.is_terminal s = ok b := by
  cases s <;> exact ⟨_, rfl⟩

/-- Forward direction: a terminal tag evaluates to `ok true`. -/
theorem AgentStatus.is_terminal_true_of_terminal
    {s : state.AgentStatus}
    (h : s = state.AgentStatus.Completed
       ∨ s = state.AgentStatus.Failed
       ∨ s = state.AgentStatus.Cancelled) :
    state.AgentStatus.is_terminal s = ok true := by
  rcases h with rfl | rfl | rfl <;> rfl

/-- Dual direction: a non-terminal tag evaluates to `ok false`. -/
theorem AgentStatus.is_terminal_false_of_nonterminal
    {s : state.AgentStatus}
    (h : s = state.AgentStatus.Queued
       ∨ s = state.AgentStatus.Running
       ∨ s = state.AgentStatus.Suspended
       ∨ s = state.AgentStatus.Cancelling) :
    state.AgentStatus.is_terminal s = ok false := by
  rcases h with rfl | rfl | rfl | rfl <;> rfl

/-- Kernel-level `is_terminal` is the status-level one, under the hood. -/
theorem Kernel.is_terminal_iff_status_terminal (self : kernel.Kernel) :
    kernel.Kernel.is_terminal self = state.AgentStatus.is_terminal self.status := by
  rfl

end KunaiPolicy.Invariants
