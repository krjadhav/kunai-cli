//! Session-root confinement: every file tool resolves paths against the
//! session root and refuses to escape it. Symlink-aware via canonicalization.

use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Result};

pub struct Workspace {
    root: PathBuf,
}

impl Workspace {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        let root = std::fs::canonicalize(&root)
            .map_err(|e| anyhow::anyhow!("workspace root {}: {e}", root.display()))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolve a user/model-supplied path inside the root. Absolute paths are
    /// interpreted relative to the root, `..` may not escape it.
    pub fn resolve(&self, path: &str) -> Result<PathBuf> {
        let joined = if Path::new(path).is_absolute() {
            // Treat absolute paths as relative to root unless they already
            // point inside it; this matches how coding agents treat roots.
            self.root.join(path.trim_start_matches('/'))
        } else {
            self.root.join(path)
        };
        // Normalize without touching the filesystem.
        let mut norm = PathBuf::new();
        for c in joined.components() {
            match c {
                Component::ParentDir => {
                    if !norm.pop() {
                        bail!("path escapes workspace root: {path}");
                    }
                }
                Component::CurDir => {}
                other => norm.push(other),
            }
        }
        if !norm.starts_with(&self.root) {
            bail!("path escapes workspace root: {path}");
        }
        Ok(norm)
    }

    /// Resolve and require the result to be a real file inside the root
    /// (canonicalized so symlinks can't smuggle a path outside).
    pub fn resolve_existing(&self, path: &str) -> Result<PathBuf> {
        let p = self.resolve(path)?;
        let canon = std::fs::canonicalize(&p)
            .map_err(|_| anyhow::anyhow!("not found in workspace: {path}"))?;
        if !canon.starts_with(&self.root) {
            bail!("path escapes workspace root: {path}");
        }
        Ok(canon)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_relative_and_rejects_escape() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = Workspace::new(tmp.path()).unwrap();
        assert_eq!(ws.resolve("a/b.txt").unwrap(), ws.root().join("a/b.txt"));
        assert!(ws.resolve("../escape.txt").is_err());
        assert!(ws.resolve("../../..").is_err());
        assert_eq!(
            ws.resolve("/already/absolute").unwrap(),
            ws.root().join("already/absolute")
        );
    }

    #[test]
    fn resolve_existing_catches_symlink_escape() {
        let tmp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.path(), tmp.path().join("link")).unwrap();
        }
        let ws = Workspace::new(tmp.path()).unwrap();
        assert!(ws.resolve_existing("link/secret").is_err());
    }
}
