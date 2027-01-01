//! Deterministic execution-policy kernel for the Kunai agent harness.
//!
//! The LLM proposes actions; this kernel decides whether, when, and how they
//! execute. Everything here is pure, synchronous, and deterministic: no IO, no
//! clock reads (time arrives as `Heartbeat` events), no randomness, no hash
//! maps, no panics. The whole decision logic is a single state machine,
//! [`Kernel::handle`], so every execution path passes through one auditable
//! boundary.
//!
//! Effects are returned as *data* ([`Effect`]); an async driver in `kunai-core`
//! executes them and reports outcomes back as [`KernelEvent`]s. Properties of
//! interest are therefore properties of the data the kernel emits.
//!
//! The crate is written in the extraction-friendly subset of Rust and is
//! mechanically translated to Lean 4 via Charon + Aeneas; proofs in `verif/`
//! apply to the production code, not a separate model. See
//! `docs/verification.md` for the guarantees, trusted assumptions, and
//! limitations.

mod budget;
mod cap;
mod circuit;
mod detect;
mod failure;
mod kernel;
mod permission;
mod state;

pub use budget::{Budget, BudgetConfig, Resource};
pub use cap::{CapDecision, CapGrant, ToolCap};
pub use circuit::{BreakerState, Circuit, CircuitConfig, CircuitSet};
pub use detect::{ActionRecord, ActionStatus, Scheduler};
pub use failure::{classify_tool_error, FailureClass};
pub use kernel::{
    ActionKind, ApprovalOutcome, DenyReason, Effect, HaltSignal, Kernel, KernelEvent,
    KernelResponse, PolicyConfig, Verdict,
};
pub use permission::{PermDecision, PermissionSet};
pub use state::{AgentStatus, StopReason};

/// FNV-1a 64-bit hash. Pure, deterministic, dependency-free; used for action
/// fingerprints (loop detection) and approval bindings.
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in data {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Fingerprint of a proposed action: hash of the tool name, a zero separator,
/// and the argument bytes. The kernel never parses tool arguments; it treats
/// them as opaque bytes, so fingerprinting cannot be confused by formatting.
pub fn action_fingerprint(tool: &str, args: &str) -> u64 {
    // Stream the same byte sequence (tool, zero separator, args) through
    // FNV-1a instead of materialising it: arguments can be a whole file
    // payload, and copying them byte-by-byte into a fresh Vec cost more
    // than the rest of the policy decision combined. The hash value is
    // unchanged, so loop detection and approval bindings are unaffected.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < tool.len() {
        h ^= tool.as_bytes()[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h ^= 0;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    let mut i = 0;
    while i < args.len() {
        h ^= args.as_bytes()[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_matches_materialised_hash() {
        // Oracle: the pre-streaming construction, verbatim.
        fn legacy(tool: &str, args: &str) -> u64 {
            let mut bytes = Vec::with_capacity(tool.len() + args.len() + 1);
            for b in tool.as_bytes() {
                bytes.push(*b);
            }
            bytes.push(0);
            for b in args.as_bytes() {
                bytes.push(*b);
            }
            fnv1a64(&bytes)
        }
        let big = "x".repeat(65_536);
        for (tool, args) in [
            ("", ""),
            ("read_file", ""),
            ("", "{}"),
            ("read_file", "{\"path\":\"f1.rs\"}"),
            ("write_file", big.as_str()),
            ("bash", "echo \u{0} nul and \u{1f600}"),
        ] {
            assert_eq!(action_fingerprint(tool, args), legacy(tool, args));
        }
        // Separator still prevents (tool,args) boundary confusion.
        assert_ne!(action_fingerprint("ab", "c"), action_fingerprint("a", "bc"));
    }
}

/// Replay a journal of events from an empty kernel: fold [`Kernel::handle`]
/// over the log. Crash recovery is exactly this function; determinism of
/// `handle` makes replay faithful. Unknown/late events are no-ops by design,
/// so replay is total.
pub fn replay(config: PolicyConfig, events: &[KernelEvent]) -> Kernel {
    // Named `k` rather than `kernel` so the extracted code has no
    // module/variable name clash.
    let mut k = Kernel::new(config);
    for e in events {
        k.handle(e.clone());
    }
    k
}
