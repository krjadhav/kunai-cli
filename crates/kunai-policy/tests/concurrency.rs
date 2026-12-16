//! Concurrency tests: many threads driving one kernel through a mutex, as a
//! GPUI/CLI front-end with concurrent cancellation might. The kernel itself
//! is single-threaded by design (one decision maker); the test proves the
//! serialization discipline holds and every decision is consistent with a
//! valid serial order — the journal.

use std::sync::{Arc, Mutex};

use kunai_policy::*;

#[test]
fn concurrent_proposers_see_a_consistent_serial_order() {
    let cfg = PolicyConfig::for_harness(false, 64);
    let kernel = Arc::new(Mutex::new(Kernel::new(cfg.clone())));
    let journal = Arc::new(Mutex::new(Vec::<KernelEvent>::new()));

    // Prime: start the run (journaled like every other event).
    {
        let mut k = kernel.lock().unwrap();
        k.handle(KernelEvent::Start);
        journal.lock().unwrap().push(KernelEvent::Start);
    }

    let mut handles = Vec::new();
    for t in 0..8u64 {
        let kernel = kernel.clone();
        let journal = journal.clone();
        handles.push(std::thread::spawn(move || {
            let mut next_id = 1_000_000 * (t + 1);
            for i in 0..200 {
                let ev = if i % 17 == 16 {
                    KernelEvent::Heartbeat { now_ms: 1_000 + (t * 200 + i) * 7 }
                } else {
                    let id = next_id;
                    next_id += 1;
                    KernelEvent::Propose {
                        id,
                        kind: ActionKind::Tool,
                        tool: "read_file".to_string(),
                        arguments: format!("{{\"path\":\"t{t}-{i}.txt\"}}"),
                        idempotent: true,
                        deps: Vec::new(),
                    }
                };
                // Handle and journal under one critical section so the
                // recorded serial order is exactly the execution order.
                let resp = {
                    let mut k = kernel.lock().unwrap();
                    let resp = k.handle(ev.clone());
                    journal.lock().unwrap().push(ev);
                    assert!(
                        resp.effects.is_empty()
                            || matches!(
                                resp.verdict,
                                Some(Verdict::Approved { .. }) | Some(Verdict::Retry { .. })
                            ),
                        "effect without admission"
                    );
                    resp
                };
                // Report success for admitted work so actions drain and the
                // run can actually make progress.
                if let Some(Verdict::Approved { id }) = resp.verdict {
                    let done = KernelEvent::Outcome { id, ok: true, error: None, summary: None };
                    let mut k = kernel.lock().unwrap();
                    k.handle(done.clone());
                    journal.lock().unwrap().push(done);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let final_kernel = kernel.lock().unwrap().clone();
    let log = journal.lock().unwrap().clone();
    // Any interleaving of the mutex must be equivalent to replaying the
    // recorded serial order: the journal is the single source of truth.
    let rebuilt = replay(cfg, &log);
    assert_eq!(final_kernel, rebuilt);
    // Heartbeats from different threads race, so now_ms may have been fed
    // non-monotonically; the kernel ignores retrograde beats by design, so
    // the replay (same order, same ignores) still agrees — asserted above.
}
