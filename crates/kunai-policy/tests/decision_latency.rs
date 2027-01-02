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

/// Retained ledger bytes for tool names as a session grows: records carry
/// an interned tool id, so name bytes are bounded by distinct tools, not
/// by action count. Exact capacities, plus propose+outcome latency on the
/// same mixed-tool workload.
#[test]
#[ignore]
fn ledger_tool_name_retention() {
    const TOOLS: [&str; 6] = ["read_file", "write_file", "edit_file", "list_dir", "grep", "bash"];
    // bash allowed, so every proposal is admitted and completed.
    let bench_config = || {
        let mut c = PolicyConfig::for_harness(true, 1_000_000);
        c.budget.tool_calls = 1_000_000;
        c.max_repeats = 1_000_000;
        c
    };
    let n = 10_000u64;
    let mut k = Kernel::new(bench_config());
    k.handle(KernelEvent::Start);
    for id in 1..=n {
        k.handle(KernelEvent::Propose {
            id,
            kind: ActionKind::Tool,
            tool: TOOLS[(id as usize) % 6].to_string(),
            arguments: format!("{{\"n\":{id}}}"),
            idempotent: true,
            deps: Vec::new(),
        });
        k.handle(ok(id));
    }
    let acts = k.scheduler().actions();
    println!(
        "n={} record_size={} records_bytes={} interned_tools={} retained_tool_name_bytes={}",
        acts.len(),
        std::mem::size_of::<ActionRecord>(),
        acts.len() * std::mem::size_of::<ActionRecord>(),
        k.scheduler().interned_tool_count(),
        k.scheduler().retained_tool_name_bytes()
    );
    let mut samples = Vec::new();
    for _ in 0..7 {
        let mut k = Kernel::new(bench_config());
        k.handle(KernelEvent::Start);
        let events: Vec<KernelEvent> = (1..=2_000u64)
            .map(|id| KernelEvent::Propose {
                id,
                kind: ActionKind::Tool,
                tool: TOOLS[(id as usize) % 6].to_string(),
                arguments: format!("{{\"n\":{id}}}"),
                idempotent: true,
                deps: Vec::new(),
            })
            .collect();
        let t = Instant::now();
        for (i, ev) in events.into_iter().enumerate() {
            k.handle(ev);
            k.handle(ok(i as u64 + 1));
        }
        samples.push(t.elapsed().as_nanos() as f64 / 2_000.0);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "mixed-tool propose+outcome median {:.0} ns/pair (min {:.0}, max {:.0})",
        samples[3], samples[0], samples[6]
    );
}
