//! Check the same main-branch version the installer builds.
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use semver::Version;

const MANIFEST: &str = "https://raw.githubusercontent.com/krjadhav/kunai-cli/main/Cargo.toml";
const INSTALLER: &str =
    "https://raw.githubusercontent.com/krjadhav/kunai-cli/main/scripts/install.sh";

fn manifest_version(body: &str) -> Option<Version> {
    let manifest: toml::Value = body.parse().ok()?;
    manifest
        .get("workspace")?
        .get("package")?
        .get("version")?
        .as_str()?
        .parse()
        .ok()
}

async fn latest(client: &reqwest::Client, url: &str, cache: Option<&Path>) -> Option<Version> {
    let response = async {
        let body = client
            .get(url)
            .send()
            .await
            .ok()?
            .error_for_status()
            .ok()?
            .text()
            .await
            .ok()?;
        manifest_version(&body)
    }
    .await;
    if let Some(version) = response {
        if let Some(path) = cache {
            let _ = save_version(path, &version);
        }
        return Some(version);
    }
    let cached = std::fs::read_to_string(cache?).ok()?;
    // Accept the timestamp + version format from early builds, too.
    cached.lines().last()?.parse().ok()
}

fn save_version(path: &Path, version: &Version) -> Result<()> {
    let dir = path.parent().context("missing cache directory")?;
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    writeln!(file, "{version}")?;
    file.persist(path)?;
    Ok(())
}

/// Returns true when the installer finished and this process should exit.
pub async fn require_current() -> Result<bool> {
    let current = Version::parse(env!("CARGO_PKG_VERSION"))?;
    let cache =
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/kunai/version-check"));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .build()?;
    let Some(new) = latest(&client, MANIFEST, cache.as_deref()).await else {
        return Ok(false);
    };
    if new <= current {
        return Ok(false);
    }
    eprintln!("Kunai {new} is required (installed {current}).");
    if !io::stdin().is_terminal() || !io::stderr().is_terminal() {
        bail!("Update with: curl -fsSL {INSTALLER} | sh");
    }
    eprint!("Install the update now? [Y/n] ");
    io::stderr().flush()?;
    let mut answer = String::new();
    if io::stdin().read_line(&mut answer)? == 0
        || !matches!(
            answer.trim().to_ascii_lowercase().as_str(),
            "" | "y" | "yes"
        )
    {
        bail!("Update required to start Kunai.");
    }
    let exe = std::env::current_exe()?;
    let script = client
        .get(INSTALLER)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let status = Command::new("sh")
        .args(["-c", &script])
        .env("KUNAI_REF", "main")
        .env(
            "KUNAI_INSTALL_DIR",
            exe.parent().context("missing install directory")?,
        )
        .status()?;
    if !status.success() {
        bail!("Installer failed with {status}");
    }
    eprintln!("Update installed. Run kunai again.");
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_only_workspace_package_version() {
        let manifest = "[package]\nversion='9.0.0'\n[workspace.package]\nversion='0.10.0'";
        assert!(manifest_version(manifest).unwrap() > Version::new(0, 9, 9));
        assert!(manifest_version("[workspace.package]\nversion='bad'").is_none());
    }

    #[tokio::test]
    async fn checks_each_launch_and_remembers_required_updates_offline() {
        let mut server = mockito::Server::new_async().await;
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("version-check");
        let client = reqwest::Client::new();
        let url = server.url();
        for version in ["0.5.0", "0.6.0"] {
            let reply = server
                .mock("GET", "/")
                .with_body(format!("[workspace.package]\nversion='{version}'"))
                .create_async()
                .await;
            assert_eq!(
                latest(&client, &url, Some(&cache)).await,
                version.parse().ok()
            );
            reply.assert_async().await;
            reply.remove_async().await;
        }
        assert_eq!(
            latest(&client, &url, Some(&cache)).await,
            Some(Version::new(0, 6, 0))
        );
        assert_eq!(latest(&client, &url, None).await, None);
    }
}
