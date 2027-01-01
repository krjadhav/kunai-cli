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

/// Retained-argument bound: exact bytes (len and capacity) the ledger
/// still holds after N completed large-argument actions, plus the
/// propose+outcome pair cost at that size. Terminal records are never
/// re-executed (reconcile/retry/approval only touch open actions), so
/// retained argument bytes should not grow with completed history.
#[test]
#[ignore]
fn ledger_retained_arguments_after_completion() {
    for (arg_bytes, pairs) in [(4_096usize, 2_000u64), (65_536, 200)] {
        let payload = "x".repeat(arg_bytes);
        let mut samples = Vec::new();
        let mut retained = (0usize, 0usize);
        for _ in 0..7 {
            let events: Vec<KernelEvent> = (1..=pairs)
                .map(|id| KernelEvent::Propose {
                    id,
                    kind: ActionKind::Tool,
                    tool: "write_file".to_string(),
                    arguments: format!("{id}:{payload}"),
                    idempotent: true,
                    deps: Vec::new(),
                })
                .collect();
            let mut k = Kernel::new(config());
            k.handle(KernelEvent::Start);
            let t = Instant::now();
            for (i, ev) in events.into_iter().enumerate() {
                let r = k.handle(ev);
                assert!(matches!(r.verdict, Some(Verdict::Approved { .. })));
                k.handle(ok(i as u64 + 1));
            }
            samples.push(t.elapsed().as_nanos() as f64 / pairs as f64);
            retained = k
                .scheduler()
                .actions()
                .iter()
                .fold((0, 0), |(len, cap), a| {
                    (len + a.arguments.len(), cap + a.arguments.capacity())
                });
            assert_eq!(k.scheduler().open_count(), 0);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "arg_bytes={arg_bytes:>6} pairs={pairs} retained_len={} retained_cap={} \
             propose+outcome median {:>9.0} ns/pair (min {:.0}, max {:.0})",
            retained.0, retained.1, samples[3], samples[0], samples[6]
        );
    }
}

/// Same pair, but with large opaque arguments (a `write_file` payload).
/// Events are pre-built outside the timed region so the measurement is the
/// kernel's decision cost, not the driver's event construction. The ledger
/// retains every record, so pair counts shrink as arguments grow.
#[test]
#[ignore]
fn decision_latency_vs_argument_size() {
    for (arg_bytes, pairs) in [(64usize, 2_000u64), (4_096, 2_000), (65_536, 200)] {
        let payload = "x".repeat(arg_bytes);
        let mut samples = Vec::new();
        for _ in 0..7 {
            let events: Vec<KernelEvent> = (1..=pairs)
                .map(|id| KernelEvent::Propose {
                    id,
                    kind: ActionKind::Tool,
                    tool: "write_file".to_string(),
                    // Distinct per id (loop detection), same length class.
                    arguments: format!("{id}:{payload}"),
                    idempotent: true,
                    deps: Vec::new(),
                })
                .collect();
            let mut k = Kernel::new(config());
            k.handle(KernelEvent::Start);
            let t = Instant::now();
            for (i, ev) in events.into_iter().enumerate() {
                let r = k.handle(ev);
                assert!(matches!(r.verdict, Some(Verdict::Approved { .. })));
                k.handle(ok(i as u64 + 1));
            }
            samples.push(t.elapsed().as_nanos() as f64 / pairs as f64);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "arg_bytes={arg_bytes:>6}  propose+outcome median {:>9.0} ns/pair  (min {:.0}, max {:.0})",
            samples[3], samples[0], samples[6]
        );
    }
}
