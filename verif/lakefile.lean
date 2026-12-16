import Lake
open Lake DSL

-- The Aeneas Lean library (Rust-std models for the extracted kernel). Fetch
-- it first: ./scripts/fetch-aeneas.sh
require aeneas from "vendor/aeneas/backends/lean"

package «kunai-verif» where
  leanOptions := #[⟨`weak.linter.dupNamespace, false⟩]

@[default_target] lean_lib KunaiPolicy
