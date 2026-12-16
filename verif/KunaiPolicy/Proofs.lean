module
public import KunaiPolicy.Funs
public import Aeneas.Tactic.Step
@[expose] public section

/-!
# Proofs about the Kunai policy kernel

These theorems are about the *production* Rust code of `crates/kunai-policy`,
mechanically translated to Lean by Charon + Aeneas. There is no independent
reference model: the functions proved about below are the extracted versions
of the exact functions running in the harness.

## What is formally proved here

- `budget.Budget.charge_le` / `charge_ok`: the unified budget is monotone —
  a charge never increases any resource, and a successful charge decreases
  exactly the charged resource by exactly the charged amount. Every budget
  mutation in the kernel (turns, provider requests, tool calls, retries,
  wall-clock) goes through this one function, so this is the kernel-side
  invariant behind "bounded execution".

## What is NOT proved here (and how it is covered instead)

The kernel-level invariants (terminal closure, effects-only-on-admission,
approval integrity, completion honesty, replay equivalence) are stated in
`docs/verification.md` and checked mechanically by the seeded property-based
trace tests in `crates/kunai-policy/tests/trace.rs`, which assert them after
every one of tens of thousands of random events. They are *tested*, not
proved; this file deliberately contains no `sorry` and no claims beyond what
is proved.

## Trusted assumptions (audited)

- the Charon/Aeneas translation of the used Rust subset is faithful;
- Aeneas's `loop` combinator (`partial_fixpoint`) is a trusted primitive
  (used by functions this file does not reason about);
- the `FunsExternal` axioms (Rust `core::fmt` debug machinery) are never
  called by the budget functions — they exist only to type-check derived
  `Debug` impls.
-/

open Aeneas Aeneas.Std Result ControlFlow Error Aeneas.Step

namespace KunaiPolicy.Proofs

open kunai_policy

set_option maxHeartbeats 1000000

/-!
## Budget: the unified budget is monotone

`charge` only ever moves resources downward, field by field, and charges
exactly what it was asked to charge on success. This is invariant I1 of
`docs/verification.md` at the primitive level.
-/

/-- Pure projection mirroring `Budget::remaining`. -/
def Budget.remaining_of (self : budget.Budget) (resource : budget.Resource) : Std.U64 :=
  match resource with
  | budget.Resource.Turns => self.remaining_turns
  | budget.Resource.ProviderRequests => self.remaining_provider_requests
  | budget.Resource.ToolCalls => self.remaining_tool_calls
  | budget.Resource.Retries => self.remaining_retries
  | budget.Resource.WallMs => self.remaining_wall_ms

@[step]
theorem budget.Budget.remaining_spec (self : budget.Budget) (resource : budget.Resource) :
  budget.Budget.remaining self resource ⦃ x =>
    x = Budget.remaining_of self resource ⦄ := by
  cases resource <;> simp [budget.Budget.remaining, Budget.remaining_of]

@[step]
theorem budget.Budget.set_remaining_spec (self : budget.Budget) (resource : budget.Resource)
  (n : Std.U64) :
  budget.Budget.set_remaining self resource n ⦃ self1 =>
    self1 = match resource with
      | budget.Resource.Turns => { self with remaining_turns := n }
      | budget.Resource.ProviderRequests => { self with remaining_provider_requests := n }
      | budget.Resource.ToolCalls => { self with remaining_tool_calls := n }
      | budget.Resource.Retries => { self with remaining_retries := n }
      | budget.Resource.WallMs => { self with remaining_wall_ms := n } ⦄ := by
  cases resource <;> simp [budget.Budget.set_remaining]

/-- A charge never increases any of the five resources. -/
@[step]
theorem budget.Budget.charge_le (self : budget.Budget) (resource : budget.Resource)
  (n : Std.U64) :
  budget.Budget.charge self resource n ⦃ okv self1 =>
    self1.remaining_turns.val ≤ self.remaining_turns.val ∧
    self1.remaining_provider_requests.val ≤ self.remaining_provider_requests.val ∧
    self1.remaining_tool_calls.val ≤ self.remaining_tool_calls.val ∧
    self1.remaining_retries.val ≤ self.remaining_retries.val ∧
    self1.remaining_wall_ms.val ≤ self.remaining_wall_ms.val ⦄
  := by
  unfold budget.Budget.charge
  step* +splitIte by scalar_tac
  cases resource <;> simp_all [Budget.remaining_of] <;> scalar_tac

/-- A successful charge decreases exactly the charged resource by exactly
the charged amount. -/
@[step]
theorem budget.Budget.charge_ok (self : budget.Budget) (resource : budget.Resource)
  (n : Std.U64) :
  budget.Budget.charge self resource n ⦃ okv self1 =>
    okv = true →
    (Budget.remaining_of self1 resource).val = (Budget.remaining_of self resource).val - n.val ⦄
  := by
  unfold budget.Budget.charge
  step* +splitIte by scalar_tac
  cases resource <;> simp_all [Budget.remaining_of] <;> scalar_tac

end KunaiPolicy.Proofs
