//! Typed failure classification.
//!
//! Every action outcome is classified into a [`FailureClass`]. The class — not
//! the raw error text — drives retry, circuit-breaker, and stop decisions, so
//! failure handling is deterministic and auditable. Classification matches on
//! stable markers that Kunai's own tools emit (see `crates/kunai-core` and
//! `crates/kunai-temporal`), never on free-form model text.


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum FailureClass {
    /// Worth retrying after a delay (flaky IO, transient server errors).
    Transient,
    /// A deadline fired; retrying is safe if the operation is idempotent.
    Timeout,
    /// The policy or OS denied the action. Never retried; counts against
    /// nothing but honesty — the model must not be allowed to brute-force it.
    PermissionDenied,
    /// A budget ran out. The run must wind down, not retry.
    ResourceExhausted,
    /// Bad arguments / unknown tool / not found: the model made a mistake.
    /// Never retried verbatim (the loop detector would catch that anyway).
    InvalidInput,
    /// Unrecoverable error. The run fails if a provider action dies this way.
    Permanent,
    /// The process crashed mid-action and the tool is not idempotent, so the
    /// outcome is unknowable. Reported to the model as an error; the action
    /// is never silently re-executed.
    UnknownOutcome,
}

/// Deterministic classification of a tool/driver error message.
///
/// Precedence is fixed top-to-bottom; the first match wins. Markers are
/// emitted by Kunai's own code paths (timeout context, workspace confinement,
/// argument validation, journal recovery), so classification cannot be
/// spoofed by model output alone — but even if it were, the worst case is a
/// misclassified *retry decision*, never a policy bypass: permission
/// decisions are made from the action, not from this classification.
pub fn classify_tool_error(msg: &str) -> FailureClass {
    if contains(msg, "outcome unknown") {
        FailureClass::UnknownOutcome
    } else if contains(msg, "escapes workspace") || contains(msg, "permission denied") {
        FailureClass::PermissionDenied
    } else if contains(msg, "budget exhausted") {
        FailureClass::ResourceExhausted
    } else if contains(msg, "timed out") || contains(msg, "deadline") {
        FailureClass::Timeout
    } else if contains(msg, "invalid JSON")
        || contains(msg, "missing string argument")
        || contains(msg, "unknown tool")
        || contains(msg, "not found in workspace")
        || contains(msg, "expected exactly 1 occurrence")
    {
        FailureClass::InvalidInput
    } else if contains(msg, "transient") || contains(msg, "please retry") {
        FailureClass::Transient
    } else {
        FailureClass::Permanent
    }
}

fn contains(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    let mut start = 0;
    while start + n.len() <= h.len() {
        let mut j = 0;
        while j < n.len() && h[start + j] == n[j] {
            j += 1;
        }
        if j == n.len() {
            return true;
        }
        start += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_stable_markers() {
        assert_eq!(
            classify_tool_error("bash: timed out"),
            FailureClass::Timeout
        );
        assert_eq!(
            classify_tool_error("error: path escapes workspace root: ../x"),
            FailureClass::PermissionDenied
        );
        assert_eq!(
            classify_tool_error("error: invalid JSON arguments: oops"),
            FailureClass::InvalidInput
        );
        assert_eq!(
            classify_tool_error("unknown tool: frobnicate"),
            FailureClass::InvalidInput
        );
        assert_eq!(
            classify_tool_error("outcome unknown: process crashed mid-action"),
            FailureClass::UnknownOutcome
        );
        assert_eq!(
            classify_tool_error("budget exhausted: retries"),
            FailureClass::ResourceExhausted
        );
        assert_eq!(
            classify_tool_error("disk quota exceeded"),
            FailureClass::Permanent
        );
        assert_eq!(
            classify_tool_error("transient connection reset"),
            FailureClass::Transient
        );
    }

    #[test]
    fn classification_is_deterministic_and_total() {
        for msg in [
            "",
            "x",
            "error: error: error:",
            "unicode: → ✓ timed out",
            "TIMED OUT uppercase does not match (stable markers are lowercase)",
        ] {
            let a = classify_tool_error(msg);
            let b = classify_tool_error(msg);
            assert_eq!(a, b);
        }
    }
}
