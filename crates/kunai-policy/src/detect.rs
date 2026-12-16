//! Action scheduler: dependency tracking, loop detection, and the action
//! ledger.
//!
//! The ledger records every proposed action and its terminal status. Two
//! guarantees rest on it:
//!
//! * **Dependencies.** An action is only admitted once every action it
//!   declares a dependency on has completed successfully; otherwise it is
//!   [`Verdict::Deferred`]. The agent loop proposes tool calls from one turn
//!   with dependencies on the same turn's earlier calls, so a crash mid-turn
//!   cannot leave later mutations replayed without their predecessors.
//!
//! * **Loop detection.** Each admission is fingerprinted
//!   (tool + arguments); the N-th identical proposal within a run is rejected
//!   with [`Verdict::RejectedLoop`]. Models in a rut re-emit the same call;
//!   the budget is the backstop, this is the tripwire.
//!
//! * **Mandatory completion.** Terminal transitions out of the kernel refuse
//!   to fire while any action is `Pending` or `Running` (see `Kernel`), so a
//!   run can never end with unresolved work in flight.


use crate::action_fingerprint;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum ActionStatus {
    /// Admitted, effect emitted, outcome not yet reported.
    Running,
    /// Awaiting an approval decision.
    AwaitingApproval,
    CompletedOk,
    /// Terminal failure; the classified failure travels with the record via
    /// the kernel's outcome event, not here (kept small for extraction).
    CompletedErr,
    /// Denied by policy; terminal, no effect ever emitted.
    Denied,
    /// The process crashed mid-action and the tool was not idempotent: the
    /// outcome is unknowable and the action is never re-executed.
    UnknownOutcome,
}

impl ActionStatus {
    pub fn is_open(self) -> bool {
        matches!(self, ActionStatus::Running | ActionStatus::AwaitingApproval)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct ActionRecord {
    pub id: u64,
    pub kind: crate::ActionKind,
    pub tool: String,
    pub arguments: String,
    pub fingerprint: u64,
    pub idempotent: bool,
    pub status: ActionStatus,
    pub attempts: u32,
}

/// Scheduler state: the ledger plus fingerprint counts for loop detection.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct Scheduler {
    actions: Vec<ActionRecord>,
    /// (fingerprint, times admitted). Linear-scan map: sets are tiny.
    seen: Vec<(u64, u32)>,
}

impl Scheduler {
    pub fn new() -> Self {
        Self {
            actions: Vec::new(),
            seen: Vec::new(),
        }
    }

    pub fn actions(&self) -> &[ActionRecord] {
        &self.actions
    }

    pub fn find(&self, id: u64) -> Option<&ActionRecord> {
        let mut i = 0;
        while i < self.actions.len() {
            if self.actions[i].id == id {
                return self.actions.get(i);
            }
            i += 1;
        }
        None
    }

    fn find_mut(&mut self, id: u64) -> Option<&mut ActionRecord> {
        let mut i = 0;
        while i < self.actions.len() {
            if self.actions[i].id == id {
                return self.actions.get_mut(i);
            }
            i += 1;
        }
        None
    }

    pub fn contains(&self, id: u64) -> bool {
        self.find(id).is_some()
    }

    /// Ids of dependencies that have not completed successfully.
    pub fn unmet_deps(&self, deps: &[u64]) -> Vec<u64> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < deps.len() {
            let d = deps[i];
            let satisfied = match self.status_of(d) {
                Some(status) => status == ActionStatus::CompletedOk,
                None => false,
            };
            if !satisfied {
                out.push(d);
            }
            i += 1;
        }
        out
    }

    /// Owned-copy accessors. Returning values instead of references keeps
    /// the extraction-friendly subset honest (no borrowed matches in loops).
    pub fn status_of(&self, id: u64) -> Option<ActionStatus> {
        match self.find(id) {
            Some(r) => Some(r.status),
            None => None,
        }
    }

    pub fn record_of(&self, id: u64) -> Option<ActionRecord> {
        match self.find(id) {
            Some(r) => Some(r.clone()),
            None => None,
        }
    }

    /// How many times this fingerprint has been admitted so far.
    pub fn seen_count(&self, fingerprint: u64) -> u32 {
        let mut i = 0;
        while i < self.seen.len() {
            if self.seen[i].0 == fingerprint {
                return self.seen[i].1;
            }
            i += 1;
        }
        0
    }

    /// Register a fresh proposal. Returns `false` on duplicate id.
    pub fn insert(&mut self, record: ActionRecord) -> bool {
        if self.contains(record.id) {
            return false;
        }
        self.actions.push(record);
        true
    }

    /// Count an admission toward loop detection.
    pub fn note_admission(&mut self, fingerprint: u64) {
        let mut i = 0;
        while i < self.seen.len() {
            if self.seen[i].0 == fingerprint {
                self.seen[i].1 = self.seen[i].1.saturating_add(1);
                return;
            }
            i += 1;
        }
        self.seen.push((fingerprint, 1));
    }

    pub fn set_status(&mut self, id: u64, status: ActionStatus) {
        if let Some(rec) = self.find_mut(id) {
            rec.status = status;
        }
    }

    pub fn bump_attempts(&mut self, id: u64) {
        if let Some(rec) = self.find_mut(id) {
            rec.attempts = rec.attempts.saturating_add(1);
        }
    }

    pub fn attempts(&self, id: u64) -> u32 {
        self.find(id).map(|r| r.attempts).unwrap_or(0)
    }

    pub fn open_count(&self) -> u32 {
        let mut n = 0u32;
        let mut i = 0;
        while i < self.actions.len() {
            if self.actions[i].status.is_open() {
                n = n.saturating_add(1);
            }
            i += 1;
        }
        n
    }

    /// Fingerprint helper re-exported for callers building records.
    pub fn fingerprint(tool: &str, args: &str) -> u64 {
        action_fingerprint(tool, args)
    }
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(id: u64, tool: &str, fp: u64) -> ActionRecord {
        ActionRecord {
            id,
            kind: crate::ActionKind::Tool,
            tool: tool.to_string(),
            arguments: String::new(),
            fingerprint: fp,
            idempotent: true,
            status: ActionStatus::Running,
            attempts: 1,
        }
    }

    #[test]
    fn duplicate_ids_rejected() {
        let mut s = Scheduler::new();
        assert!(s.insert(rec(1, "read_file", 10)));
        assert!(!s.insert(rec(1, "read_file", 10)));
        assert_eq!(s.open_count(), 1);
    }

    #[test]
    fn deps_gate_admission() {
        let mut s = Scheduler::new();
        s.insert(rec(1, "write_file", 10));
        assert_eq!(s.unmet_deps(&[1]), vec![1]);
        s.set_status(1, ActionStatus::CompletedOk);
        assert!(s.unmet_deps(&[1]).is_empty());
        // Unknown deps are unmet, never silently satisfied.
        assert_eq!(s.unmet_deps(&[99]), vec![99]);
        // A failed dep does not satisfy.
        s.insert(rec(2, "write_file", 20));
        s.set_status(2, ActionStatus::CompletedErr);
        assert_eq!(s.unmet_deps(&[2]), vec![2]);
    }

    #[test]
    fn loop_counts_admissions() {
        let mut s = Scheduler::new();
        assert_eq!(s.seen_count(42), 0);
        s.note_admission(42);
        s.note_admission(42);
        assert_eq!(s.seen_count(42), 2);
        s.note_admission(7);
        assert_eq!(s.seen_count(7), 1);
        assert_eq!(s.seen_count(42), 2);
    }
}
