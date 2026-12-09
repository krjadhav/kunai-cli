//! Session persistence: each run gets a directory under `.kunai/sessions/`
//! containing `transcript.jsonl` (one JSON record per turn) and `meta.json`.
//! Sessions are plain files so they outlive any single process, and a later
//! front-end can resume or inspect them.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::agent::Turn;

#[derive(Debug, Serialize, Deserialize)]
pub struct SessionMeta {
    pub id: String,
    pub started_at: String,
    pub root: String,
    pub provider: String,
    pub model: String,
    pub prompt: String,
}

pub struct Session {
    pub dir: PathBuf,
    transcript: PathBuf,
}

impl Session {
    pub fn create(root: &Path, provider: &str, model: &str, prompt: &str) -> Result<Self> {
        let id = format!("{}", chrono::Utc::now().format("%Y%m%d-%H%M%S"));
        let dir = root.join(".kunai/sessions").join(&id);
        std::fs::create_dir_all(&dir)?;
        let meta = SessionMeta {
            id: id.clone(),
            started_at: chrono::Utc::now().to_rfc3339(),
            root: root.display().to_string(),
            provider: provider.into(),
            model: model.into(),
            prompt: prompt.into(),
        };
        std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
        Ok(Self { transcript: dir.join("transcript.jsonl"), dir })
    }

    pub fn append_turn(&self, turn: &Turn) -> Result<()> {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.transcript)?;
        writeln!(f, "{}", serde_json::to_string(turn)?)?;
        f.flush()?;
        Ok(())
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn load_transcript(path: &Path) -> Result<Vec<Turn>> {
        let text = std::fs::read_to_string(path).context("read transcript")?;
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).context("parse turn"))
            .collect()
    }
}
