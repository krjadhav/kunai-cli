//! Agent lifecycle state machine.
//!
//! ```text
//! Queued --Start--> Running --Suspend--> Suspended --Resume--> Running
//!                     |                         |
//!                     v                         v
//!                  Cancelling <----- Cancel -----+
//!                     |         (terminal below)
//!   Running/Suspended --RequestStop (drained)--> Completed | Failed
//!   Cancelling (drained) -----------------------> Cancelled
//! ```
//!
//! Terminal states ([`AgentStatus::Completed`], [`AgentStatus::Failed`],
//! [`AgentStatus::Cancelled`]) have no outgoing transitions. That closure is
//! one of the formally stated invariants (see `verif/`).


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum AgentStatus {
    Queued,
    Running,
    Suspended,
    Cancelling,
    Completed,
    Failed,
    Cancelled,
}

impl AgentStatus {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            AgentStatus::Completed | AgentStatus::Failed | AgentStatus::Cancelled
        )
    }
}

/// Why a run stopped. Recorded on every terminal transition so summaries are
/// honest: [`StopReason::Finished`] is only ever set after a `finish` action
/// actually completed successfully (another formal invariant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum StopReason {
    NotStopped,
    Finished,
    BudgetExhausted,
    ModelStopped,
    Cancelled,
    Failed,
}
