//! Permission policy.
//!
//! Three deterministic decisions for a proposed action: allow, deny, or
//! require approval. Deny-lists beat allow-lists; a tool absent from both is
//! denied by default (fail closed). Bash is additionally gated by the
//! harness-level `allow_bash` switch — the kernel never lets a tool through
//! that the harness did not register.


use crate::ActionKind;

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct PermissionSet {
    /// Tools the model may call without asking.
    pub allow: Vec<String>,
    /// Tools the model may never call (checked first).
    pub deny: Vec<String>,
    /// Tools that require a human approval bound to the exact action.
    pub require_approval: Vec<String>,
    /// Harness-level bash gate. A `bash` proposal with this off is denied
    /// even if `bash` appears in `allow`.
    pub allow_bash: bool,
}

impl PermissionSet {
    /// Default harness permissions: every built-in file tool is allowed,
    /// bash is gated on `allow_bash`, nothing requires approval. Approval
    /// requirements are an explicit operator choice.
    pub fn builtin(allow_bash: bool) -> Self {
        let mut allow = vec![
            "read_file".to_string(),
            "write_file".to_string(),
            "edit_file".to_string(),
            "list_dir".to_string(),
            "grep".to_string(),
            "finish".to_string(),
        ];
        if allow_bash {
            // The harness registers the bash tool exactly when allow_bash is
            // set; the permission set mirrors that registration.
            allow.push("bash".to_string());
        }
        Self {
            allow,
            deny: Vec::new(),
            require_approval: Vec::new(),
            allow_bash,
        }
    }

    pub fn decide(&self, kind: ActionKind, tool: &str) -> PermDecision {
        if kind == ActionKind::Provider {
            // Provider requests are governed by budget and circuit, not by
            // tool lists; the harness itself configured the provider.
            return PermDecision::Allow;
        }
        if self.listed(&self.deny, tool) {
            return PermDecision::Deny;
        }
        if tool == "bash" && !self.allow_bash {
            return PermDecision::Deny;
        }
        if self.listed(&self.require_approval, tool) {
            return PermDecision::RequireApproval;
        }
        if self.listed(&self.allow, tool) {
            return PermDecision::Allow;
        }
        PermDecision::Deny
    }

    fn listed(&self, list: &[String], tool: &str) -> bool {
        let mut i = 0;
        while i < list.len() {
            if list[i] == tool {
                return true;
            }
            i += 1;
        }
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum PermDecision {
    Allow,
    Deny,
    RequireApproval,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fail_closed_by_default() {
        let ps = PermissionSet::builtin(false);
        assert_eq!(ps.decide(ActionKind::Tool, "read_file"), PermDecision::Allow);
        assert_eq!(ps.decide(ActionKind::Tool, "bash"), PermDecision::Deny);
        assert_eq!(ps.decide(ActionKind::Tool, "rm_rf"), PermDecision::Deny);
        // Provider requests bypass tool lists but are still budgeted.
        assert_eq!(ps.decide(ActionKind::Provider, "anything"), PermDecision::Allow);
    }

    #[test]
    fn bash_gate_overrides_allow_list() {
        let mut ps = PermissionSet::builtin(false);
        ps.allow.push("bash".to_string());
        assert_eq!(ps.decide(ActionKind::Tool, "bash"), PermDecision::Deny);
        let ps = PermissionSet::builtin(true);
        assert_eq!(ps.decide(ActionKind::Tool, "bash"), PermDecision::Allow);
    }

    #[test]
    fn deny_beats_allow_and_approval() {
        let mut ps = PermissionSet::builtin(false);
        ps.allow.push("danger".to_string());
        ps.require_approval.push("danger".to_string());
        ps.deny.push("danger".to_string());
        assert_eq!(ps.decide(ActionKind::Tool, "danger"), PermDecision::Deny);
    }

    #[test]
    fn approval_required_for_listed_tools() {
        let mut ps = PermissionSet::builtin(false);
        ps.require_approval.push("write_file".to_string());
        assert_eq!(
            ps.decide(ActionKind::Tool, "write_file"),
            PermDecision::RequireApproval
        );
        assert_eq!(ps.decide(ActionKind::Tool, "read_file"), PermDecision::Allow);
    }
}
