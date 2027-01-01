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
//!
//! * **Bounded retention.** A record's `arguments` (possibly a whole file
//!   payload) are dropped the moment the action reaches a terminal status.
//!   Every consumer of the retained arguments — admission effects, retry
//!   re-execution, approval admission, `reconcile` — only ever touches
//!   *open* (`Running`/`AwaitingApproval`) actions, and no kernel
//!   transition moves a terminal action back to open, so the payload is
//!   provably dead at that point. Loop detection keeps the fingerprint,
//!   dependencies keep the status, duplicate checks keep the id, and
//!   replay re-derives the same dropped state from the journal events
//!   (which retain the full arguments durably). Ledger memory therefore
//!   grows with the number of actions, not with the total size of every
//!   payload ever proposed.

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
    /// (fingerprint, times admitted), kept sorted by fingerprint so loop
    /// detection is a binary search, not a scan that grows with the number
    /// of distinct actions in the session. Inserting a new fingerprint
    /// shifts the tail (a memmove); repeat admissions only increment.
    seen: Vec<(u64, u32)>,
    /// Cached count of open (Running/AwaitingApproval) actions, maintained
    /// by `insert`/`set_status` so `open_count` is O(1). The kernel asks
    /// for it on every event; rescanning the whole ledger each time made
    /// decision latency grow linearly with session length.
    open: u32,
    /// Largest id ever inserted (actions are never removed). A lookup for
    /// a larger id is certainly absent — the common case, since drivers
    /// allocate ids monotonically — so duplicate checks on fresh proposals
    /// are O(1) instead of a full ledger scan.
    max_id: u64,
}

impl Scheduler {
    pub fn new() -> Self {
        Self {
            actions: Vec::new(),
            seen: Vec::new(),
            open: 0,
            max_id: 0,
        }
    }

    pub fn actions(&self) -> &[ActionRecord] {
        &self.actions
    }

    /// Index of `id` in the ledger, scanning newest-first: outcomes and
    /// status updates almost always name a recent action, so the common
    /// case touches O(1) records regardless of ledger size. Worst case
    /// (old or absent id at or below `max_id`) remains a full scan.
    fn index_of(&self, id: u64) -> Option<usize> {
        if !self.actions.is_empty() && id > self.max_id {
            return None;
        }
        let mut i = 0;
        while i < self.actions.len() {
            let idx = self.actions.len() - 1 - i;
            if self.actions[idx].id == id {
                return Some(idx);
            }
            i += 1;
        }
        None
    }

    pub fn find(&self, id: u64) -> Option<&ActionRecord> {
        match self.index_of(id) {
            Some(idx) => self.actions.get(idx),
            None => None,
        }
    }

    fn find_mut(&mut self, id: u64) -> Option<&mut ActionRecord> {
        match self.index_of(id) {
            Some(idx) => self.actions.get_mut(idx),
            None => None,
        }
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

    /// Position of `fingerprint` in the sorted `seen` table, or the
    /// position where it would be inserted to keep the table sorted.
    fn seen_pos(&self, fingerprint: u64) -> (usize, bool) {
        let mut lo = 0usize;
        let mut hi = self.seen.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.seen[mid].0 < fingerprint {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let found = lo < self.seen.len() && self.seen[lo].0 == fingerprint;
        (lo, found)
    }

    /// How many times this fingerprint has been admitted so far.
    pub fn seen_count(&self, fingerprint: u64) -> u32 {
        let (pos, found) = self.seen_pos(fingerprint);
        if found {
            self.seen[pos].1
        } else {
            0
        }
    }

    /// Register a fresh proposal. Returns `false` on duplicate id.
    /// A record inserted already terminal (denied at proposal time) never
    /// emits an effect, so its arguments are dropped on insert.
    pub fn insert(&mut self, mut record: ActionRecord) -> bool {
        if self.contains(record.id) {
            return false;
        }
        if !record.status.is_open() {
            record.arguments = String::new();
        }
        if record.id > self.max_id {
            self.max_id = record.id;
        }
        if record.status.is_open() {
            self.open = self.open.saturating_add(1);
        }
        self.actions.push(record);
        true
    }

    /// Count an admission toward loop detection.
    pub fn note_admission(&mut self, fingerprint: u64) {
        let (pos, found) = self.seen_pos(fingerprint);
        if found {
            self.seen[pos].1 = self.seen[pos].1.saturating_add(1);
        } else {
            self.seen.insert(pos, (fingerprint, 1));
        }
    }

    pub fn set_status(&mut self, id: u64, status: ActionStatus) {
        // Read the old status first so the cached open count stays exact
        // across every transition, including open -> open.
        let was_open = match self.find(id) {
            Some(rec) => rec.status.is_open(),
            None => return,
        };
        if let Some(rec) = self.find_mut(id) {
            rec.status = status;
            if !status.is_open() {
                // Terminal: no transition re-opens this action and every
                // arguments consumer (retry, approval, reconcile) only
                // touches open actions, so release the payload buffer
                // instead of retaining it for the rest of the run.
                rec.arguments = String::new();
            }
        }
        if was_open && !status.is_open() {
            self.open = self.open.saturating_sub(1);
        } else if !was_open && status.is_open() {
            self.open = self.open.saturating_add(1);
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
        self.open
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
    fn open_count_tracks_every_transition() {
        let mut s = Scheduler::new();
        assert_eq!(s.open_count(), 0);
        s.insert(rec(1, "read_file", 10)); // Running: open
        let mut denied = rec(2, "bash", 20);
        denied.status = ActionStatus::Denied;
        s.insert(denied); // terminal on insert: not open
        assert_eq!(s.open_count(), 1);
        // Open -> open keeps the count.
        s.set_status(1, ActionStatus::AwaitingApproval);
        assert_eq!(s.open_count(), 1);
        // Open -> terminal decrements; repeating it does not go negative.
        s.set_status(1, ActionStatus::CompletedOk);
        s.set_status(1, ActionStatus::CompletedOk);
        assert_eq!(s.open_count(), 0);
        // Terminal -> open (retry re-admission shape) increments.
        s.set_status(1, ActionStatus::Running);
        assert_eq!(s.open_count(), 1);
        // Unknown id is a no-op.
        s.set_status(99, ActionStatus::CompletedOk);
        assert_eq!(s.open_count(), 1);
    }

    #[test]
    fn lookups_exact_for_out_of_order_and_absent_ids() {
        let mut s = Scheduler::new();
        for id in [50u64, 3, 900, 17] {
            assert!(s.insert(rec(id, "read_file", id)));
        }
        for id in [50u64, 3, 900, 17] {
            assert!(s.contains(id));
            assert_eq!(s.status_of(id), Some(ActionStatus::Running));
        }
        // Absent below max_id (full scan) and above it (early exit).
        assert!(!s.contains(4));
        assert!(!s.contains(901));
        assert_eq!(s.status_of(901), None);
        // Duplicate of the largest id still rejected.
        assert!(!s.insert(rec(900, "read_file", 900)));
        assert_eq!(s.open_count(), 4);
    }

    #[test]
    fn terminal_records_drop_arguments_open_records_keep_them() {
        let mut s = Scheduler::new();
        let mut open = rec(1, "write_file", 10);
        open.arguments = "x".repeat(4_096);
        assert!(s.insert(open));
        assert_eq!(s.actions()[0].arguments.capacity(), 4_096);
        // Open -> open keeps the payload (approval/retry/reconcile).
        s.set_status(1, ActionStatus::AwaitingApproval);
        assert_eq!(s.actions()[0].arguments.len(), 4_096);
        s.set_status(1, ActionStatus::Running);
        // Every terminal status drops len and capacity.
        for status in [
            ActionStatus::CompletedOk,
            ActionStatus::CompletedErr,
            ActionStatus::Denied,
            ActionStatus::UnknownOutcome,
        ] {
            let mut r = rec(2, "write_file", 20);
            r.arguments = "y".repeat(1_024);
            let mut s2 = Scheduler::new();
            assert!(s2.insert(r));
            s2.set_status(2, status);
            assert_eq!(s2.actions()[0].arguments.len(), 0, "{status:?}");
            assert_eq!(s2.actions()[0].arguments.capacity(), 0, "{status:?}");
            // Fingerprint/id/status survive for loop/deps/duplicate checks.
            assert_eq!(s2.actions()[0].fingerprint, 20);
            assert_eq!(s2.status_of(2), Some(status));
        }
        // Inserted already terminal (denied at proposal): dropped on insert.
        let mut denied = rec(3, "bash", 30);
        denied.status = ActionStatus::Denied;
        denied.arguments = "z".repeat(1_024);
        assert!(s.insert(denied));
        assert_eq!(s.actions()[1].arguments.capacity(), 0);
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

    #[test]
    fn seen_counts_exact_over_many_fingerprints() {
        // Deterministic pseudo-random fingerprints admitted in scrambled
        // order, checked against a naive count kept alongside.
        let mut s = Scheduler::new();
        let mut oracle: Vec<(u64, u32)> = Vec::new();
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..2_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let fp = x % 300;
            s.note_admission(fp);
            match oracle.iter_mut().find(|(f, _)| *f == fp) {
                Some(e) => e.1 += 1,
                None => oracle.push((fp, 1)),
            }
        }
        for fp in 0..320u64 {
            let want = oracle
                .iter()
                .find(|(f, _)| *f == fp)
                .map(|e| e.1)
                .unwrap_or(0);
            assert_eq!(s.seen_count(fp), want, "fp {fp}");
        }
    }
}
