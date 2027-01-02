//! The policy kernel: one state machine, one entry point.
//!
//! [`Kernel::handle`] is the *only* way anything changes. The LLM's proposals
//! arrive as [`KernelEvent::Propose`]; the kernel answers with a [`Verdict`]
//! and, only when the verdict admits execution, an [`Effect`] for the driver
//! to run. Every guarantee in `docs/verification.md` is a theorem about this
//! function and the data it returns.


use crate::budget::{Budget, BudgetConfig, Resource};
use crate::cap::{CapDecision, CapGrant};
use crate::circuit::{CircuitConfig, CircuitSet};
use crate::detect::{ActionRecord, ActionStatus, Scheduler};
use crate::failure::{classify_tool_error, FailureClass};
use crate::permission::{PermDecision, PermissionSet};
use crate::state::{AgentStatus, StopReason};

/// What kind of action is being proposed. Provider requests and tool calls
/// flow through the same admission pipeline (budget, circuit, loop detection);
/// they differ only in which budget resources they charge and how failures
/// affect the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum ActionKind {
    Provider,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct PolicyConfig {
    pub budget: BudgetConfig,
    pub circuit: CircuitConfig,
    pub permissions: PermissionSet,
    /// Pre-boot capability grant. When `Some`, a proposed tool must appear
    /// in the grant (and have quota remaining, if any) for the kernel to
    /// consider any other gate. When `None`, capability enforcement is
    /// bypassed and `permissions` alone governs tool admission; this is the
    /// legacy behaviour and remains the default via `for_harness`.
    pub caps: Option<CapGrant>,
    /// Identical (tool, arguments) admissions allowed per run; the next one
    /// is rejected as a loop.
    pub max_repeats: u32,
    /// Maximum execution attempts (first try + retries) for one action.
    pub max_attempts_per_action: u32,
    pub retry_base_delay_ms: u64,
    pub retry_max_delay_ms: u64,
}

impl PolicyConfig {
    /// Harness defaults, aligned with the existing CLI limits. `max_turns`
    /// feeds the turn budget so the kernel never allows more than the
    /// harness asked for.
    pub fn for_harness(allow_bash: bool, max_turns: u64) -> Self {
        Self {
            budget: BudgetConfig {
                turns: max_turns,
                provider_requests: max_turns,
                ..BudgetConfig::default()
            },
            circuit: CircuitConfig::default(),
            permissions: PermissionSet::builtin(allow_bash),
            caps: None,
            max_repeats: 4,
            max_attempts_per_action: 2,
            retry_base_delay_ms: 250,
            retry_max_delay_ms: 4_000,
        }
    }
}

/// Input to the kernel. Events are the journal: persisting them in order and
/// later folding [`crate::replay`] over them reconstructs the exact state.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum KernelEvent {
    /// Queued -> Running.
    Start,
    /// Advance the kernel clock; charges elapsed wall-clock budget.
    Heartbeat { now_ms: u64 },
    /// The driver (on the model's behalf) proposes an action.
    Propose {
        id: u64,
        kind: ActionKind,
        tool: String,
        arguments: String,
        idempotent: bool,
        deps: Vec<u64>,
    },
    /// The driver reports an action's outcome (at-least-once safe: repeats
    /// are no-ops once the action is terminal).
    Outcome {
        id: u64,
        ok: bool,
        error: Option<String>,
        /// Driver-extracted `summary` field, honored only for a successful
        /// `finish` action.
        summary: Option<String>,
    },
    /// Event-driven suspension: no new work is admitted while suspended.
    Suspend,
    Resume,
    /// Cancellation: in-flight work drains, then the run is Cancelled.
    Cancel,
    /// Human/operator decision on a pending approval. The nonce, action id,
    /// and fingerprint must match the pending request exactly.
    DecideApproval {
        nonce: u64,
        id: u64,
        fingerprint: u64,
        granted: bool,
    },
    /// The model replied without tool calls: the run may end once work drains.
    ModelDone,
    /// The driver asks to end the run. Refused (no transition) while any
    /// action is unresolved — mandatory completion.
    RequestStop,
}

/// The decision for one proposed action.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum Verdict {
    /// Admitted; `effects` in the response carry the execution.
    Approved { id: u64 },
    Denied { id: u64, reason: DenyReason },
    /// Dependencies unfinished; `missing` lists them. Re-propose later.
    Deferred { id: u64, missing: Vec<u64> },
    /// The action failed transiently/timed out and was re-admitted; the
    /// driver re-executes it after `delay_ms`. Bounded by
    /// `max_attempts_per_action` and the retry budget.
    Retry { id: u64, attempt: u32, delay_ms: u64 },
    /// Execution requires an approval bound to (nonce, id, fingerprint).
    RequireApproval { id: u64, nonce: u64, fingerprint: u64 },
    /// Identical proposal admitted too many times.
    RejectedLoop { id: u64, fingerprint: u64, seen: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum DenyReason {
    Permission,
    CircuitOpen,
    Suspended,
    NotRunning,
    Cancelled,
    Terminal,
    DuplicateId,
    BudgetExhausted,
    /// The pre-boot capability grant does not include this tool.
    CapabilityNotGranted,
    /// The pre-boot capability grant declared a per-tool quota and it is
    /// exhausted. Separate from `BudgetExhausted` (which is run-global) so
    /// an auditor can see which bound bit first.
    CapabilityQuotaExhausted,
}

/// Whether an approval decision was accepted. `Granted` consumes the pending
/// approval; execution still depends on the verdict (a granted approval can
/// still hit a circuit breaker or exhausted budget).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum ApprovalOutcome {
    Granted,
    Rejected,
    /// Nonce unknown or (id, fingerprint) mismatch: the decision is denied
    /// and the pending approval is left intact for a correct decision.
    Mismatch,
}

/// An effect the driver must execute. The kernel emits these only alongside
/// an `Approved`/`Retry` verdict — this is the "verified runtime controls
/// execution" boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct Effect {
    pub id: u64,
    pub kind: ActionKind,
    pub tool: String,
    pub arguments: String,
}

/// Tells the driver to stop proposing new work and drain: the run is ending.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum HaltSignal {
    BudgetExhausted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct KernelResponse {
    pub status: AgentStatus,
    pub verdict: Option<Verdict>,
    pub approval: Option<ApprovalOutcome>,
    pub effects: Vec<Effect>,
    pub open_actions: u32,
    pub halt: Option<HaltSignal>,
}

impl KernelResponse {
    fn bare(status: AgentStatus, open: u32) -> Self {
        Self {
            status,
            verdict: None,
            approval: None,
            effects: Vec::new(),
            open_actions: open,
            halt: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
struct PendingApproval {
    nonce: u64,
    id: u64,
    fingerprint: u64,
}

/// The complete policy state. `handle` is the only mutator.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct Kernel {
    config: PolicyConfig,
    status: AgentStatus,
    stop_reason: StopReason,
    budget: Budget,
    circuits: CircuitSet,
    scheduler: Scheduler,
    approvals: Vec<PendingApproval>,
    saw_finish: bool,
    finish_summary: String,
    budget_exhausted: bool,
    provider_failed: bool,
    model_done: bool,
    now_ms: u64,
    next_nonce: u64,
    /// Per-tool admitted-call counts, consulted against `config.caps`. One
    /// entry per distinct tool name; linear-scanned on each proposal (same
    /// style as `PermissionSet::listed`) to stay inside the extraction
    /// subset.
    cap_usage: Vec<CapUsage>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
struct CapUsage {
    tool: String,
    admitted: u32,
}

impl Kernel {
    pub fn new(config: PolicyConfig) -> Self {
        Self {
            budget: Budget::from_config(config.budget),
            config,
            status: AgentStatus::Queued,
            stop_reason: StopReason::NotStopped,
            circuits: CircuitSet::new(),
            scheduler: Scheduler::new(),
            approvals: Vec::new(),
            saw_finish: false,
            finish_summary: String::new(),
            budget_exhausted: false,
            provider_failed: false,
            model_done: false,
            now_ms: 0,
            next_nonce: 0,
            cap_usage: Vec::new(),
        }
    }

    fn cap_calls_so_far(&self, tool: &str) -> u32 {
        let mut i = 0;
        while i < self.cap_usage.len() {
            if self.cap_usage[i].tool == tool {
                return self.cap_usage[i].admitted;
            }
            i += 1;
        }
        0
    }

    fn cap_record_admission(&mut self, tool: &str) {
        let mut i = 0;
        while i < self.cap_usage.len() {
            if self.cap_usage[i].tool == tool {
                self.cap_usage[i].admitted =
                    self.cap_usage[i].admitted.saturating_add(1);
                return;
            }
            i += 1;
        }
        self.cap_usage.push(CapUsage {
            tool: tool.to_string(),
            admitted: 1,
        });
    }

    // ----------------------------------------------------------- getters --
    pub fn status(&self) -> AgentStatus {
        self.status
    }
    pub fn stop_reason(&self) -> StopReason {
        self.stop_reason
    }
    pub fn budget(&self) -> &Budget {
        &self.budget
    }
    pub fn config(&self) -> &PolicyConfig {
        &self.config
    }
    pub fn scheduler(&self) -> &Scheduler {
        &self.scheduler
    }
    pub fn saw_finish(&self) -> bool {
        self.saw_finish
    }
    pub fn finish_summary(&self) -> &str {
        &self.finish_summary
    }
    pub fn now_ms(&self) -> u64 {
        self.now_ms
    }
    pub fn is_terminal(&self) -> bool {
        self.status.is_terminal()
    }
    pub fn circuit(&self, name: &str) -> Option<&crate::circuit::Circuit> {
        self.circuits.get(name)
    }

    fn circuit_name<'a>(kind: ActionKind, tool: &'a str) -> &'a str {
        // Borrowed: allocating a fresh String for the breaker name on
        // every admission and outcome was pure overhead.
        match kind {
            ActionKind::Provider => "provider",
            ActionKind::Tool => tool,
        }
    }

    fn delay_for_attempt(&self, attempt: u32) -> u64 {
        // attempt >= 1. Exponential growth with an explicit cap; saturating
        // arithmetic, no panics, no overflow.
        let mut delay = self.config.retry_base_delay_ms;
        let mut i = 1;
        while i < attempt {
            delay = delay.saturating_mul(2);
            if delay >= self.config.retry_max_delay_ms {
                return self.config.retry_max_delay_ms;
            }
            i = i.saturating_add(1);
        }
        if delay > self.config.retry_max_delay_ms {
            self.config.retry_max_delay_ms
        } else {
            delay
        }
    }

    /// The single entry point. Deterministic: same state + same event => same
    /// response and same new state. Total: never fails, never panics.
    pub fn handle(&mut self, event: KernelEvent) -> KernelResponse {
        // Terminal closure: no event has any effect in a terminal state.
        if self.is_terminal() {
            return KernelResponse::bare(self.status, self.scheduler.open_count());
        }
        match event {
            KernelEvent::Start => self.on_start(),
            KernelEvent::Heartbeat { now_ms } => self.on_heartbeat(now_ms),
            KernelEvent::Propose {
                id,
                kind,
                tool,
                arguments,
                idempotent,
                deps,
            } => self.on_propose(id, kind, tool, arguments, idempotent, deps),
            KernelEvent::Outcome {
                id,
                ok,
                error,
                summary,
            } => self.on_outcome(id, ok, error, summary),
            KernelEvent::Suspend => {
                if self.status == AgentStatus::Running {
                    self.status = AgentStatus::Suspended;
                }
                KernelResponse::bare(self.status, self.scheduler.open_count())
            }
            KernelEvent::Resume => {
                if self.status == AgentStatus::Suspended {
                    self.status = AgentStatus::Running;
                }
                KernelResponse::bare(self.status, self.scheduler.open_count())
            }
            KernelEvent::Cancel => {
                if self.status == AgentStatus::Running || self.status == AgentStatus::Suspended {
                    self.status = AgentStatus::Cancelling;
                    self.maybe_finish_cancellation();
                }
                KernelResponse::bare(self.status, self.scheduler.open_count())
            }
            KernelEvent::DecideApproval {
                nonce,
                id,
                fingerprint,
                granted,
            } => self.on_decide_approval(nonce, id, fingerprint, granted),
            KernelEvent::ModelDone => {
                if self.status == AgentStatus::Running {
                    self.model_done = true;
                }
                KernelResponse::bare(self.status, self.scheduler.open_count())
            }
            KernelEvent::RequestStop => self.on_request_stop(),
        }
    }

    fn on_start(&mut self) -> KernelResponse {
        if self.status == AgentStatus::Queued {
            self.status = AgentStatus::Running;
        }
        KernelResponse::bare(self.status, self.scheduler.open_count())
    }

    fn on_heartbeat(&mut self, now_ms: u64) -> KernelResponse {
        // The driver feeds a single monotonic clock; late heartbeats are
        // ignored so wall budget is charged exactly once per instant.
        if now_ms > self.now_ms {
            let elapsed = now_ms - self.now_ms;
            // Partial charge: spend what is left, mark exhaustion when the
            // heartbeat outruns the remainder.
            let left = self.budget.remaining(Resource::WallMs);
            let spend = if elapsed < left { elapsed } else { left };
            let _charged = self.budget.charge(Resource::WallMs, spend);
            if elapsed >= left {
                self.budget_exhausted = true;
            }
            self.now_ms = now_ms;
        }
        let mut resp = KernelResponse::bare(self.status, self.scheduler.open_count());
        if self.budget_exhausted {
            resp.halt = Some(HaltSignal::BudgetExhausted);
        }
        resp
    }

    /// Shared admission tail used by `Propose` (after permission) and by a
    /// granted approval: loop detection, circuit breaker, budget. Returns
    /// the verdict, any execution effect, and the ledger status the caller
    /// must record for the action (Running when admitted, Denied
    /// otherwise). Returning the status instead of writing it here lets
    /// `Propose` admit before inserting its record, so the owned
    /// tool/arguments strings move into the ledger instead of being
    /// cloned to build the record and cloned again to insert it (the
    /// effect copy below is the only one that remains).
    fn admit(
        &mut self,
        id: u64,
        kind: ActionKind,
        tool: &str,
        arguments: &str,
        fp: u64,
    ) -> (Verdict, Vec<Effect>, ActionStatus) {
        // Unified budget, fail closed: once any resource is exhausted, no
        // further work of any kind is admitted.
        if self.budget_exhausted {
            return (
                Verdict::Denied { id, reason: DenyReason::BudgetExhausted },
                Vec::new(),
                ActionStatus::Denied,
            );
        }
        // Loop detection.
        let seen = self.scheduler.seen_count(fp);
        if seen.saturating_add(1) > self.config.max_repeats {
            return (
                Verdict::RejectedLoop {
                    id,
                    fingerprint: fp,
                    seen,
                },
                Vec::new(),
                ActionStatus::Denied,
            );
        }
        // Circuit breaker.
        let cname = Self::circuit_name(kind, tool);
        if !self.circuits.may_proceed(cname, self.now_ms, &self.config.circuit) {
            return (
                Verdict::Denied { id, reason: DenyReason::CircuitOpen },
                Vec::new(),
                ActionStatus::Denied,
            );
        }
        // Budget. One charge point for every admitted action.
        let charge_ok = match kind {
            ActionKind::Provider => {
                let a = self.budget.charge(Resource::Turns, 1);
                let b = self.budget.charge(Resource::ProviderRequests, 1);
                a && b
            }
            ActionKind::Tool => self.budget.charge(Resource::ToolCalls, 1),
        };
        if !charge_ok {
            self.budget_exhausted = true;
            return (
                Verdict::Denied { id, reason: DenyReason::BudgetExhausted },
                Vec::new(),
                ActionStatus::Denied,
            );
        }
        // Admit. The effect is the one unavoidable copy of tool/arguments:
        // the ledger keeps the originals for replay/reconcile.
        self.scheduler.note_admission(fp);
        let mut effects = Vec::new();
        effects.push(Effect {
            id,
            kind,
            tool: tool.to_string(),
            arguments: arguments.to_string(),
        });
        (Verdict::Approved { id }, effects, ActionStatus::Running)
    }

    fn on_propose(
        &mut self,
        id: u64,
        kind: ActionKind,
        tool: String,
        arguments: String,
        idempotent: bool,
        deps: Vec<u64>,
    ) -> KernelResponse {
        let mut resp = KernelResponse::bare(self.status, self.scheduler.open_count());
        // Lifecycle gate: only Running admits work. Suspension and
        // cancellation are event-driven; nothing here infers anything.
        let deny = match self.status {
            AgentStatus::Running => None,
            AgentStatus::Suspended => Some(DenyReason::Suspended),
            AgentStatus::Cancelling => Some(DenyReason::Cancelled),
            _ => Some(DenyReason::NotRunning),
        };
        if let Some(reason) = deny {
            resp.verdict = Some(Verdict::Denied { id, reason });
            return resp;
        }
        // Duplicate ids would corrupt the ledger.
        if self.scheduler.contains(id) {
            resp.verdict = Some(Verdict::Denied {
                id,
                reason: DenyReason::DuplicateId,
            });
            return resp;
        }
        // Dependency gate.
        let missing = self.scheduler.unmet_deps(&deps);
        if !missing.is_empty() {
            resp.verdict = Some(Verdict::Deferred { id, missing });
            return resp;
        }
        let fp = Scheduler::fingerprint(&tool, &arguments);
        // Intern the name: the ledger keeps one copy per distinct tool,
        // not one heap allocation per action. Every path below inserts
        // this record, so interning here cannot orphan an entry. The
        // gates below read the local `tool` string directly.
        let tool_id = self.scheduler.intern_tool(&tool);
        let mut record = ActionRecord {
            id,
            kind,
            tool_id,
            arguments,
            fingerprint: fp,
            idempotent,
            status: ActionStatus::Running, // refined below
            attempts: 0,
        };
        // Capability gate (pre-boot grant). Runs before the finer permission
        // gate so a tool outside the grant is refused with a distinct reason
        // an auditor can recognise.
        if let Some(caps) = &self.config.caps {
            let decision = caps.decide(kind, &tool, self.cap_calls_so_far(&tool));
            let cap_reason = match decision {
                CapDecision::Granted => None,
                CapDecision::NotGranted => Some(DenyReason::CapabilityNotGranted),
                CapDecision::QuotaExhausted => Some(DenyReason::CapabilityQuotaExhausted),
            };
            if let Some(reason) = cap_reason {
                record.status = ActionStatus::Denied;
                let _ = self.scheduler.insert(record);
                resp.verdict = Some(Verdict::Denied { id, reason });
                resp.open_actions = self.scheduler.open_count();
                return resp;
            }
        }
        // Permission gate.
        match self.config.permissions.decide(kind, &tool) {
            PermDecision::Deny => {
                record.status = ActionStatus::Denied;
                let _ = self.scheduler.insert(record);
                resp.verdict = Some(Verdict::Denied {
                    id,
                    reason: DenyReason::Permission,
                });
                resp.open_actions = self.scheduler.open_count();
                return resp;
            }
            PermDecision::RequireApproval => {
                record.status = ActionStatus::AwaitingApproval;
                let _ = self.scheduler.insert(record);
                let nonce = self.next_nonce;
                self.next_nonce = self.next_nonce.saturating_add(1);
                self.approvals.push(PendingApproval {
                    nonce,
                    id,
                    fingerprint: fp,
                });
                resp.verdict = Some(Verdict::RequireApproval {
                    id,
                    nonce,
                    fingerprint: fp,
                });
                resp.open_actions = self.scheduler.open_count();
                return resp;
            }
            PermDecision::Allow => {}
        }
        // Admit before inserting: admit's gates (budget, loop, circuit)
        // do not consult this action's ledger entry, and the returned
        // status is what the inserted record carries, so the final state
        // is identical to insert-then-admit without cloning the record.
        let (verdict, effects, status) =
            self.admit(id, kind, &tool, &record.arguments, fp);
        record.status = status;
        let _ = self.scheduler.insert(record);
        // Caps count admitted tool calls. Approved, Retry, and RejectedLoop
        // all pass through `admit`; only an Approved tool execution emits an
        // Effect carrying the fingerprint, and that is what we count. The
        // Retry path re-emits the same fingerprint but is still a new call
        // from the capability-ledger's point of view.
        // Only maintain the usage ledger when a grant exists to consult
        // it; with `caps: None` it was written on every admission and
        // read never. (Config is immutable, so this cannot change a
        // later decision.)
        if self.config.caps.is_some() && kind == ActionKind::Tool && !effects.is_empty() {
            self.cap_record_admission(&effects[0].tool);
        }
        resp.verdict = Some(verdict);
        resp.effects = effects;
        resp.open_actions = self.scheduler.open_count();
        if self.budget_exhausted {
            resp.halt = Some(HaltSignal::BudgetExhausted);
        }
        resp
    }

    fn on_decide_approval(
        &mut self,
        nonce: u64,
        id: u64,
        fingerprint: u64,
        granted: bool,
    ) -> KernelResponse {
        let mut resp = KernelResponse::bare(self.status, self.scheduler.open_count());
        // Find the pending approval by nonce.
        // Find the pending approval by nonce.
        let mut idx: Option<usize> = None;
        let mut i = 0;
        while i < self.approvals.len() {
            if self.approvals[i].nonce == nonce {
                idx = Some(i);
                break;
            }
            i += 1;
        }
        let pending = match idx {
            Some(i) => self.approvals[i].clone(),
            None => {
                resp.approval = Some(ApprovalOutcome::Mismatch);
                return resp;
            }
        };
        // Approval integrity: nonce, action id, and fingerprint must all
        // match. A decision for a different action (replayed, forged, or
        // crossed wires) is denied and consumes nothing.
        if pending.id != id || pending.fingerprint != fingerprint {
            resp.approval = Some(ApprovalOutcome::Mismatch);
            return resp;
        }
        // Drop the consumed approval, preserving order for determinism.
        let mut kept: Vec<PendingApproval> = Vec::new();
        let mut i = 0;
        while i < self.approvals.len() {
            if self.approvals[i].nonce != nonce {
                kept.push(self.approvals[i].clone());
            }
            i += 1;
        }
        self.approvals = kept;
        if !granted {
            self.scheduler.set_status(id, ActionStatus::Denied);
            resp.approval = Some(ApprovalOutcome::Rejected);
            resp.verdict = Some(Verdict::Denied {
                id,
                reason: DenyReason::Permission,
            });
            resp.open_actions = self.scheduler.open_count();
            return resp;
        }
        resp.approval = Some(ApprovalOutcome::Granted);
        let rec = match self.scheduler.record_of(id) {
            Some(r) => r,
            None => return resp,
        };
        let tool_name = self.scheduler.tool_name(rec.tool_id).to_string();
        let (verdict, effects, status) =
            self.admit(rec.id, rec.kind, &tool_name, &rec.arguments, rec.fingerprint);
        self.scheduler.set_status(id, status);
        resp.verdict = Some(verdict);
        resp.effects = effects;
        resp.open_actions = self.scheduler.open_count();
        if self.budget_exhausted {
            resp.halt = Some(HaltSignal::BudgetExhausted);
        }
        resp
    }

    fn on_outcome(
        &mut self,
        id: u64,
        ok: bool,
        error: Option<String>,
        summary: Option<String>,
    ) -> KernelResponse {
        let mut resp = KernelResponse::bare(self.status, self.scheduler.open_count());
        // At-least-once reporting: only open actions accept outcomes.
        let open = match self.scheduler.status_of(id) {
            Some(status) => status.is_open(),
            None => false,
        };
        if !open {
            return resp;
        }
        if ok {
            // Success needs only kind + tool name; cloning the whole
            // record copied the (possibly file-sized) arguments on every
            // completed action for nothing.
            let (kind, tool_id) = match self.scheduler.find(id) {
                Some(r) => (r.kind, r.tool_id),
                None => return resp,
            };
            let tool_name = self.scheduler.tool_name(tool_id).to_string();
            let is_finish = tool_name == "finish";
            self.scheduler.set_status(id, ActionStatus::CompletedOk);
            let cname = Self::circuit_name(kind, &tool_name);
            self.circuits.record_success(cname);
            if is_finish {
                self.saw_finish = true;
                if let Some(s) = summary {
                    self.finish_summary = s;
                }
            }
        } else {
            let record = match self.scheduler.record_of(id) {
                Some(r) => r,
                None => return resp,
            };
            let msg = match error {
                Some(m) => m,
                None => String::new(),
            };
            let class = classify_tool_error(&msg);
            let tool_name = self.scheduler.tool_name(record.tool_id).to_string();
            let (verdict, effects) = self.resolve_failure(&record, &tool_name, class);
            resp.verdict = verdict;
            resp.effects = effects;
        }
        self.maybe_finish_cancellation();
        resp.open_actions = self.scheduler.open_count();
        resp.status = self.status;
        resp
    }

    /// Classified-failure resolution: bounded retry for transient/timeout
    /// failures of idempotent actions, UnknownOutcome stays terminal without
    /// re-execution, everything else fails terminally (and a provider
    /// terminal failure fails the run).
    fn resolve_failure(
        &mut self,
        record: &ActionRecord,
        tool: &str,
        class: FailureClass,
    ) -> (Option<Verdict>, Vec<Effect>) {
        let id = record.id;
        let cname = Self::circuit_name(record.kind, tool);
        match class {
            FailureClass::Transient | FailureClass::Timeout => {
                // A retry is a re-admission: it requires the run to be
                // Running. While suspended or cancelling, transient
                // failures resolve as terminal errors instead, so no new
                // execution is ever scheduled outside Running. Retries
                // re-execute the action, so non-idempotent tools (bash)
                // are never retried: a timed-out shell command must not
                // be run a second time behind the model's back.
                let may_reexecute =
                    self.status == AgentStatus::Running && record.idempotent;
                let attempts = self.scheduler.attempts(id);
                // No side effects inside boolean operators: the retry
                // budget charge happens as its own step.
                let mut can_retry =
                    may_reexecute && attempts < self.config.max_attempts_per_action;
                if can_retry {
                    can_retry = self.budget.charge(Resource::Retries, 1);
                }
                self.circuits.record_failure(cname, self.now_ms, &self.config.circuit);
                if can_retry {
                    self.scheduler.bump_attempts(id);
                    self.scheduler.note_admission(record.fingerprint);
                    let attempt = attempts.saturating_add(1);
                    let mut effects = Vec::new();
                    effects.push(Effect {
                        id,
                        kind: record.kind,
                        tool: tool.to_string(),
                        arguments: record.arguments.clone(),
                    });
                    (
                        Some(Verdict::Retry { id, attempt, delay_ms: self.delay_for_attempt(attempt) }),
                        effects,
                    )
                } else {
                    self.scheduler.set_status(id, ActionStatus::CompletedErr);
                    if record.kind == ActionKind::Provider {
                        self.provider_failed = true;
                    }
                    if attempts >= self.config.max_attempts_per_action {
                        // Retries exhausted: tell the driver to stop
                        // proposing once the work drains.
                        self.budget_exhausted = true;
                    }
                    (None, Vec::new())
                }
            }
            FailureClass::UnknownOutcome => {
                // Crash mid non-idempotent action: never re-execute.
                self.scheduler.set_status(id, ActionStatus::UnknownOutcome);
                (None, Vec::new())
            }
            _ => {
                self.scheduler.set_status(id, ActionStatus::CompletedErr);
                self.circuits.record_failure(cname, self.now_ms, &self.config.circuit);
                if record.kind == ActionKind::Provider {
                    self.provider_failed = true;
                }
                (None, Vec::new())
            }
        }
    }

    fn maybe_finish_cancellation(&mut self) {
        if self.status == AgentStatus::Cancelling && self.scheduler.open_count() == 0 {
            self.status = AgentStatus::Cancelled;
            self.stop_reason = StopReason::Cancelled;
        }
    }

    fn on_request_stop(&mut self) -> KernelResponse {
        let mut resp = KernelResponse::bare(self.status, self.scheduler.open_count());
        // Mandatory completion: refuse to end with unresolved work.
        if self.scheduler.open_count() > 0 {
            return resp;
        }
        if self.status == AgentStatus::Cancelling {
            self.status = AgentStatus::Cancelled;
            self.stop_reason = StopReason::Cancelled;
        } else if self.provider_failed {
            self.status = AgentStatus::Failed;
            self.stop_reason = StopReason::Failed;
        } else if self.saw_finish {
            self.status = AgentStatus::Completed;
            self.stop_reason = StopReason::Finished;
        } else if self.budget_exhausted
            || self.budget.remaining(Resource::Turns) == 0
            || self.budget.remaining(Resource::WallMs) == 0
        {
            // The turn (or wall-clock) budget is spent. This also covers a
            // driver that stops asking at its own turn cap without an
            // explicit denial: exhaustion is the honest reason.
            self.status = AgentStatus::Completed;
            self.stop_reason = StopReason::BudgetExhausted;
        } else {
            // Defensive default: the model stopped (empty reply) or the
            // driver stopped proposing for no recorded reason.
            self.status = AgentStatus::Completed;
            self.stop_reason = StopReason::ModelStopped;
        }
        resp.status = self.status;
        resp
    }

    /// Post-crash reconciliation, called once after replay. Idempotent
    /// actions still marked Running get their effect re-emitted so the driver
    /// can re-execute them; non-idempotent ones are marked UnknownOutcome and
    /// never re-run. Does not change lifecycle status or budget.
    pub fn reconcile(&mut self) -> Vec<Effect> {
        let mut effects = Vec::new();
        let mut i = 0;
        while i < self.scheduler.actions().len() {
            let rec = match self.scheduler.actions().get(i) {
                Some(r) => r.clone(),
                None => return effects,
            };
            if rec.status == ActionStatus::Running {
                if rec.idempotent {
                    effects.push(Effect {
                        id: rec.id,
                        kind: rec.kind,
                        tool: self.scheduler.tool_name(rec.tool_id).to_string(),
                        arguments: rec.arguments.clone(),
                    });
                } else {
                    self.scheduler.set_status(rec.id, ActionStatus::UnknownOutcome);
                }
            }
            i += 1;
        }
        effects
    }
}
