//! Decision-latency bench (ignored): cost of one propose+outcome pair as a
//! function of how many completed actions already sit in the ledger. A long
//! Violet Agent session accumulates thousands of actions; the policy
//! decision on each new tool call should not get slower as history grows.
//!
//! Run: cargo test --release -p kunai-policy --test decision_latency -- --ignored --nocapture

use std::time::Instant;

use kunai_policy::*;

fn config() -> PolicyConfig {
    let mut c = PolicyConfig::for_harness(false, 1_000_000);
    c.budget.tool_calls = 1_000_000;
    c.max_repeats = 1_000_000;
    c
}

fn propose(id: u64) -> KernelEvent {
    KernelEvent::Propose {
        id,
        kind: ActionKind::Tool,
        tool: "read_file".to_string(),
        arguments: format!("{{\"path\":\"f{id}.rs\"}}"),
        idempotent: true,
        deps: Vec::new(),
    }
}

fn ok(id: u64) -> KernelEvent {
    KernelEvent::Outcome {
        id,
        ok: true,
        error: None,
        summary: None,
    }
}

/// Kernel whose ledger already holds `prefill` completed actions.
fn prefilled(prefill: u64) -> Kernel {
    let mut k = Kernel::new(config());
    k.handle(KernelEvent::Start);
    for id in 1..=prefill {
        k.handle(propose(id));
        k.handle(ok(id));
    }
    k
}

#[test]
#[ignore]
fn decision_latency_vs_ledger_size() {
    for prefill in [0u64, 100, 1_000, 5_000] {
        let pairs = 2_000u64;
        let mut samples = Vec::new();
        for _ in 0..7 {
            let mut k = prefilled(prefill);
            let t = Instant::now();
            for i in 0..pairs {
                let id = prefill + 1 + i;
                let r = k.handle(propose(id));
                assert!(matches!(r.verdict, Some(Verdict::Approved { .. })));
                k.handle(ok(id));
            }
            samples.push(t.elapsed().as_nanos() as f64 / pairs as f64);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "prefill={prefill:>5}  propose+outcome median {:>9.0} ns/pair  (min {:.0}, max {:.0})",
            samples[3], samples[0], samples[6]
        );
    }
}
