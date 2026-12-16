//! Per-resource circuit breakers.
//!
//! Each named resource (the provider, or an individual tool) has a breaker
//! with three states. Consecutive failures open the breaker; while open, every
//! request is rejected outright — no effects are emitted for it. After a
//! cooldown the breaker half-opens and admits exactly one probe; the probe's
//! outcome closes the breaker or re-opens it.


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum BreakerState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct CircuitConfig {
    /// Consecutive failures that trip the breaker open.
    pub failure_threshold: u32,
    /// How long (in heartbeat milliseconds) the breaker stays open.
    pub cooldown_ms: u64,
}

impl Default for CircuitConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 3,
            cooldown_ms: 30_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct Circuit {
    name: String,
    state: BreakerState,
    consecutive_failures: u32,
    opened_at_ms: u64,
    /// In half-open state, a probe is already in flight: reject further
    /// requests until the probe reports.
    half_open_inflight: bool,
}

impl Circuit {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            state: BreakerState::Closed,
            consecutive_failures: 0,
            opened_at_ms: 0,
            half_open_inflight: false,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn state(&self) -> BreakerState {
        self.state
    }

    pub fn consecutive_failures(&self) -> u32 {
        self.consecutive_failures
    }

    /// Whether a request may proceed at `now_ms`. Open breakers reject until
    /// the cooldown elapses; half-open breakers admit only the probe.
    pub fn may_proceed(&mut self, now_ms: u64, config: &CircuitConfig) -> bool {
        match self.state {
            BreakerState::Closed => true,
            BreakerState::Open => {
                if now_ms.saturating_sub(self.opened_at_ms) >= config.cooldown_ms {
                    self.state = BreakerState::HalfOpen;
                    self.half_open_inflight = false;
                    self.half_open_admits()
                } else {
                    false
                }
            }
            BreakerState::HalfOpen => self.half_open_admits(),
        }
    }

    fn half_open_admits(&mut self) -> bool {
        if self.half_open_inflight {
            false
        } else {
            self.half_open_inflight = true;
            true
        }
    }

    pub fn record_success(&mut self) {
        self.state = BreakerState::Closed;
        self.consecutive_failures = 0;
        self.half_open_inflight = false;
    }

    pub fn record_failure(&mut self, now_ms: u64, config: &CircuitConfig) {
        self.half_open_inflight = false;
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        let threshold_reached = self.consecutive_failures >= config.failure_threshold;
        match self.state {
            BreakerState::Closed if threshold_reached => {
                self.state = BreakerState::Open;
                self.opened_at_ms = now_ms;
            }
            BreakerState::HalfOpen => {
                // A failed probe re-opens immediately, whatever the count.
                self.state = BreakerState::Open;
                self.opened_at_ms = now_ms;
            }
            _ => {}
        }
    }
}

/// A set of breakers indexed by name. Names come from trusted driver input
/// (tool names, the reserved `"provider"` name), so the set is small and
/// linear scans are fine.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct CircuitSet {
    breakers: Vec<Circuit>,
}

impl CircuitSet {
    pub fn new() -> Self {
        Self { breakers: Vec::new() }
    }

    fn find(&mut self, name: &str) -> Option<&mut Circuit> {
        let mut i = 0;
        while i < self.breakers.len() {
            if self.breakers[i].name == name {
                return self.breakers.get_mut(i);
            }
            i += 1;
        }
        None
    }

    pub fn get(&self, name: &str) -> Option<&Circuit> {
        let mut i = 0;
        while i < self.breakers.len() {
            if self.breakers[i].name == name {
                return self.breakers.get(i);
            }
            i += 1;
        }
        None
    }

    fn ensure(&mut self, name: &str) {
        if self.get(name).is_none() {
            self.breakers.push(Circuit::new(name));
        }
    }

    pub fn may_proceed(&mut self, name: &str, now_ms: u64, config: &CircuitConfig) -> bool {
        self.ensure(name);
        match self.find(name) {
            Some(c) => c.may_proceed(now_ms, config),
            None => true, // unreachable: ensure just created it
        }
    }

    pub fn record_success(&mut self, name: &str) {
        self.ensure(name);
        if let Some(c) = self.find(name) {
            c.record_success();
        }
    }

    pub fn record_failure(&mut self, name: &str, now_ms: u64, config: &CircuitConfig) {
        self.ensure(name);
        if let Some(c) = self.find(name) {
            c.record_failure(now_ms, config);
        }
    }
}

impl Default for CircuitSet {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> CircuitConfig {
        CircuitConfig {
            failure_threshold: 3,
            cooldown_ms: 100,
        }
    }

    #[test]
    fn opens_after_threshold_and_rejects_until_cooldown() {
        let mut set = CircuitSet::new();
        let c = cfg();
        assert!(set.may_proceed("provider", 0, &c));
        set.record_failure("provider", 0, &c);
        set.record_failure("provider", 0, &c);
        assert!(set.may_proceed("provider", 0, &c));
        set.record_failure("provider", 0, &c); // third: opens
        let breaker = set.get("provider").unwrap();
        assert_eq!(breaker.state(), BreakerState::Open);
        for t in [0u64, 50, 99] {
            assert!(!set.may_proceed("provider", t, &c), "open at t={t}");
        }
        // After cooldown: half-open admits exactly one probe.
        assert!(set.may_proceed("provider", 100, &c));
        assert!(!set.may_proceed("provider", 100, &c), "one probe at a time");
        // Failed probe re-opens immediately and stays open for the cooldown.
        set.record_failure("provider", 101, &c);
        assert!(!set.may_proceed("provider", 101, &c));
        assert!(!set.may_proceed("provider", 200, &c));
        // Successful probe closes the breaker.
        assert!(set.may_proceed("provider", 201, &c));
        set.record_success("provider");
        assert_eq!(set.get("provider").unwrap().state(), BreakerState::Closed);
        assert!(set.may_proceed("provider", 201, &c));
    }

    #[test]
    fn success_resets_the_failure_count() {
        let mut set = CircuitSet::new();
        let c = cfg();
        set.record_failure("tool", 0, &c);
        set.record_failure("tool", 0, &c);
        set.record_success("tool");
        set.record_failure("tool", 0, &c);
        set.record_failure("tool", 0, &c);
        // Only 2 consecutive failures: still closed.
        assert_eq!(set.get("tool").unwrap().state(), BreakerState::Closed);
        assert!(set.may_proceed("tool", 0, &c));
    }

    #[test]
    fn breakers_are_independent_per_resource() {
        let mut set = CircuitSet::new();
        let c = cfg();
        for _ in 0..3 {
            set.record_failure("a", 0, &c);
        }
        assert!(!set.may_proceed("a", 0, &c));
        assert!(set.may_proceed("b", 0, &c));
    }
}
