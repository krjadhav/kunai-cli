//! Policy runtime: the verified kernel plus its durable journal.
//!
//! Every event is appended to the journal (line-delimited JSON, flushed)
//! *before* it is applied, so a crash between the write and the handle loses
//! nothing: replaying the journal reconstructs the exact kernel state. This
//! is the write-ahead half of crash recovery; [`PolicyRuntime::reconcile`]
//! is the other half (re-planning idempotent in-flight work).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use kunai_policy::{replay, Effect, Kernel, KernelEvent, KernelResponse, PolicyConfig};

pub struct PolicyRuntime {
    pub kernel: Kernel,
    journal: Option<PathBuf>,
    recovered: bool,
    next: u64,
}

impl PolicyRuntime {
    /// Create a runtime. When `journal` points at an existing non-empty log,
    /// the kernel is rebuilt by replay (crash recovery) instead of started
    /// fresh.
    pub fn create(config: PolicyConfig, journal: Option<PathBuf>) -> Result<Self> {
        if let Some(path) = &journal {
            if path.exists() {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("read policy journal {}", path.display()))?;
                let mut events = Vec::new();
                for (lineno, line) in text.lines().enumerate() {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let ev: KernelEvent = serde_json::from_str(line)
                        .with_context(|| format!("parse policy journal line {}", lineno + 1))?;
                    events.push(ev);
                }
                if !events.is_empty() {
                    let next = replay(config.clone(), &events)
                        .scheduler()
                        .actions()
                        .iter()
                        .map(|a| a.id)
                        .max()
                        .unwrap_or(0)
                        .saturating_add(1);
                    return Ok(Self {
                        kernel: replay(config, &events),
                        journal,
                        recovered: true,
                        next,
                    });
                }
            }
        }
        let mut kernel = Kernel::new(config);
        kernel.handle(KernelEvent::Start);
        let rt = Self { kernel, journal, recovered: false, next: 1 };
        rt.append(&KernelEvent::Start)?;
        Ok(rt)
    }

    /// Journal-then-apply. The response is the kernel's decision.
    pub fn handle(&mut self, event: KernelEvent) -> Result<KernelResponse> {
        self.append(&event)?;
        Ok(self.kernel.handle(event))
    }

    fn append(&self, event: &KernelEvent) -> Result<()> {
        if let Some(path) = &self.journal {
            append_event(path, event)
        } else {
            Ok(())
        }
    }

    /// Whether this runtime was rebuilt from a journal (process recovered
    /// from a crash) rather than started fresh.
    pub fn recovered(&self) -> bool {
        self.recovered
    }

    /// After recovery: effects for idempotent actions that were in flight at
    /// the crash and must be re-executed; non-idempotent ones are marked
    /// UnknownOutcome by the kernel and never re-run.
    pub fn reconcile(&mut self) -> Vec<Effect> {
        self.kernel.reconcile()
    }

    /// The next never-used action id, continuing past anything the journal
    /// already knows about. The only id allocator: every proposal (including
    /// bookkeeping proposals like denial records) goes through here, so ids
    /// can never collide.
    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next;
        self.next = self.next.saturating_add(1);
        id
    }
}

pub fn append_event(path: &Path, event: &KernelEvent) -> Result<()> {
    use std::io::Write;
    let line = serde_json::to_string(event)?;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("open policy journal {}", path.display()))?;
    writeln!(f, "{line}")?;
    f.flush()?;
    Ok(())
}
