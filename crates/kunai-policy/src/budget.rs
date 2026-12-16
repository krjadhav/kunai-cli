//! Unified resource budget.
//!
//! All scarce resources — turns, provider requests, tool calls, retries, and
//! wall-clock milliseconds — live in one [`Budget`] and are charged through
//! one method. Charges only ever decrease fields (formally proved:
//! monotonicity), and exhaustion halts the run cleanly instead of letting a
//! loop spin forever.


use crate::state::StopReason;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub enum Resource {
    Turns,
    ProviderRequests,
    ToolCalls,
    Retries,
    WallMs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct BudgetConfig {
    pub turns: u64,
    pub provider_requests: u64,
    pub tool_calls: u64,
    pub retries: u64,
    pub wall_ms: u64,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            turns: 32,
            provider_requests: 32,
            tool_calls: 256,
            retries: 16,
            wall_ms: 1_800_000, // 30 minutes
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "journal", derive(serde::Serialize, serde::Deserialize))]
pub struct Budget {
    remaining_turns: u64,
    remaining_provider_requests: u64,
    remaining_tool_calls: u64,
    remaining_retries: u64,
    remaining_wall_ms: u64,
}

impl Budget {
    pub fn new(config: &BudgetConfig) -> Self {
        Self {
            remaining_turns: config.turns,
            remaining_provider_requests: config.provider_requests,
            remaining_tool_calls: config.tool_calls,
            remaining_retries: config.retries,
            remaining_wall_ms: config.wall_ms,
        }
    }

    pub fn from_config(config: BudgetConfig) -> Self {
        Self::new(&config)
    }

    /// Charge `n` units of `resource`. Returns `false` (and charges nothing)
    /// when the remainder is insufficient.
    pub fn charge(&mut self, resource: Resource, n: u64) -> bool {
        let remaining = self.remaining(resource);
        if remaining < n {
            return false;
        }
        self.set_remaining(resource, remaining - n);
        true
    }

    pub fn remaining(&self, resource: Resource) -> u64 {
        match resource {
            Resource::Turns => self.remaining_turns,
            Resource::ProviderRequests => self.remaining_provider_requests,
            Resource::ToolCalls => self.remaining_tool_calls,
            Resource::Retries => self.remaining_retries,
            Resource::WallMs => self.remaining_wall_ms,
        }
    }

    fn set_remaining(&mut self, resource: Resource, n: u64) {
        match resource {
            Resource::Turns => self.remaining_turns = n,
            Resource::ProviderRequests => self.remaining_provider_requests = n,
            Resource::ToolCalls => self.remaining_tool_calls = n,
            Resource::Retries => self.remaining_retries = n,
            Resource::WallMs => self.remaining_wall_ms = n,
        }
    }

    /// Total remaining units across all resources. Monotone non-increasing
    /// under `charge` — the invariant the Lean proofs establish.
    pub fn total_remaining(&self) -> u64 {
        self.remaining_turns
            .saturating_add(self.remaining_provider_requests)
            .saturating_add(self.remaining_tool_calls)
            .saturating_add(self.remaining_retries)
            .saturating_add(self.remaining_wall_ms)
    }

    /// The stop reason implied by the first exhausted resource, if any.
    pub fn exhaustion_reason(&self) -> Option<StopReason> {
        if self.remaining_turns == 0
            || self.remaining_provider_requests == 0
            || self.remaining_tool_calls == 0
            || self.remaining_wall_ms == 0
        {
            Some(StopReason::BudgetExhausted)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charges_decrease_and_fail_closed() {
        let mut b = Budget::new(&BudgetConfig {
            turns: 2,
            provider_requests: 1,
            tool_calls: 0,
            retries: 3,
            wall_ms: 10,
        });
        assert!(b.charge(Resource::Turns, 1));
        assert!(b.charge(Resource::Turns, 1));
        // Insufficient: nothing charged.
        assert!(!b.charge(Resource::Turns, 1));
        assert_eq!(b.remaining(Resource::Turns), 0);
        // Zero budget is never chargeable.
        assert!(!b.charge(Resource::ToolCalls, 1));
        assert!(b.charge(Resource::Retries, 3));
        assert!(!b.charge(Resource::Retries, 1));
        assert_eq!(b.total_remaining(), 0 + 1 + 0 + 0 + 10);
    }

    #[test]
    fn total_remaining_is_monotone_under_random_charges() {
        // Deterministic pseudo-random charge sequence (xorshift64*).
        let mut b = Budget::from_config(BudgetConfig::default());
        let mut prev = b.total_remaining();
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        let resources = [
            Resource::Turns,
            Resource::ProviderRequests,
            Resource::ToolCalls,
            Resource::Retries,
            Resource::WallMs,
        ];
        for _ in 0..10_000 {
            let r = resources[(next() % 5) as usize];
            let _ = b.charge(r, next() % 4);
            let total = b.total_remaining();
            assert!(total <= prev, "budget grew: {total} > {prev}");
            prev = total;
        }
    }
}
