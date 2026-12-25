//! Pre-boot capability grants.
//!
//! The policy kernel's `permission` module lets the operator tune which tools
//! an agent can call once a run is live; this module answers the stronger
//! question "what is this whole run *capable* of before it starts". A
//! [`CapGrant`] is fixed at kernel construction and never grows during a run.
//! Every `Propose(tool)` is checked against the grant before any other gate;
//! a tool outside the grant is denied with no effect.
//!
//! The intended use is auditing an agent's capabilities offline (seL4-style:
//! fix the capability graph pre-boot, reason about the whole team before
//! running it). Legacy configurations keep working: when a [`PolicyConfig`]
//! holds `caps: None` the kernel behaves exactly as before.
//!
//! Kept small on purpose: a run-level allow-list of tool names, with optional
//! per-tool call quotas. Finer-grained caps (path patterns, network
//! endpoints) are a natural follow-up without reshaping this type.

use crate::ActionKind;

/// A single tool capability: name plus an optional per-run call ceiling.
/// When `max_calls` is `None` the grant is only bounded by the overall
/// `tool_calls` budget.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct ToolCap {
    pub tool: String,
    pub max_calls: Option<u32>,
}

impl ToolCap {
    pub fn new(tool: impl Into<String>) -> Self {
        Self {
            tool: tool.into(),
            max_calls: None,
        }
    }

    pub fn with_max_calls(tool: impl Into<String>, max_calls: u32) -> Self {
        Self {
            tool: tool.into(),
            max_calls: Some(max_calls),
        }
    }
}

/// The run's pre-boot capability grant. If `tools` is empty, nothing is
/// granted and every tool proposal is denied (fail closed). Provider requests
/// are always admitted at this gate: the harness itself configures the
/// provider, and provider requests are governed by budget/circuit, not caps.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct CapGrant {
    pub tools: Vec<ToolCap>,
}

impl CapGrant {
    pub fn empty() -> Self {
        Self { tools: Vec::new() }
    }

    /// Grants the default built-in file tools (and bash when `allow_bash`).
    /// Mirrors `PermissionSet::builtin` so an operator who sets both and
    /// does not customise sees the same effective policy.
    pub fn builtin(allow_bash: bool) -> Self {
        let mut tools = vec![
            ToolCap::new("read_file"),
            ToolCap::new("write_file"),
            ToolCap::new("edit_file"),
            ToolCap::new("list_dir"),
            ToolCap::new("grep"),
            ToolCap::new("finish"),
        ];
        if allow_bash {
            tools.push(ToolCap::new("bash"));
        }
        Self { tools }
    }

    pub fn push(&mut self, cap: ToolCap) {
        self.tools.push(cap);
    }

    /// Lookup a tool by name. Deterministic linear scan: Vec-based (no hash
    /// maps) so the function stays inside the extraction-friendly subset.
    pub fn find(&self, tool: &str) -> Option<&ToolCap> {
        let mut i = 0;
        while i < self.tools.len() {
            if self.tools[i].tool == tool {
                return Some(&self.tools[i]);
            }
            i += 1;
        }
        None
    }

    /// Decide whether proposing `tool` of `kind` is within this grant. The
    /// `calls_so_far` argument is the number of admitted calls the kernel
    /// has already made to this tool in the current run; the kernel owns
    /// this counter so the grant stays stateless.
    pub fn decide(&self, kind: ActionKind, tool: &str, calls_so_far: u32) -> CapDecision {
        if kind == ActionKind::Provider {
            // Provider requests bypass caps (they are harness-level).
            return CapDecision::Granted;
        }
        match self.find(tool) {
            None => CapDecision::NotGranted,
            Some(cap) => match cap.max_calls {
                None => CapDecision::Granted,
                Some(limit) if calls_so_far < limit => CapDecision::Granted,
                Some(_) => CapDecision::QuotaExhausted,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum CapDecision {
    /// The grant admits this tool at the current call count.
    Granted,
    /// The tool is not in the grant at all.
    NotGranted,
    /// The tool is in the grant but its per-tool quota has been consumed.
    QuotaExhausted,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_grant_admits_nothing() {
        let g = CapGrant::empty();
        assert_eq!(
            g.decide(ActionKind::Tool, "read_file", 0),
            CapDecision::NotGranted
        );
    }

    #[test]
    fn builtin_grant_mirrors_permissions() {
        let g = CapGrant::builtin(false);
        assert_eq!(
            g.decide(ActionKind::Tool, "read_file", 0),
            CapDecision::Granted
        );
        assert_eq!(
            g.decide(ActionKind::Tool, "bash", 0),
            CapDecision::NotGranted
        );
        assert_eq!(
            CapGrant::builtin(true).decide(ActionKind::Tool, "bash", 0),
            CapDecision::Granted
        );
    }

    #[test]
    fn provider_requests_bypass_caps() {
        let g = CapGrant::empty();
        assert_eq!(
            g.decide(ActionKind::Provider, "anything", 0),
            CapDecision::Granted
        );
    }

    #[test]
    fn per_tool_quota_blocks_once_exhausted() {
        let mut g = CapGrant::empty();
        g.push(ToolCap::with_max_calls("read_file", 2));
        assert_eq!(
            g.decide(ActionKind::Tool, "read_file", 0),
            CapDecision::Granted
        );
        assert_eq!(
            g.decide(ActionKind::Tool, "read_file", 1),
            CapDecision::Granted
        );
        assert_eq!(
            g.decide(ActionKind::Tool, "read_file", 2),
            CapDecision::QuotaExhausted
        );
    }

    #[test]
    fn find_is_a_linear_scan_over_the_declared_tools() {
        let mut g = CapGrant::empty();
        g.push(ToolCap::new("read_file"));
        g.push(ToolCap::new("write_file"));
        assert!(g.find("read_file").is_some());
        assert!(g.find("write_file").is_some());
        assert!(g.find("edit_file").is_none());
    }
}
