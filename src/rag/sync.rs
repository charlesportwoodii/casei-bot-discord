use std::path::Path;
use tracing::info;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

pub fn is_git_repo(path: &Path) -> bool {
    path.join(".git").exists()
}

/// Bring the local wiki clone in line with the remote branch.
///
/// Clones shallowly when the directory is not yet a repo, otherwise fetches
/// and hard-resets. `reset --hard` rather than `pull --ff-only` because
/// `gh-pages-src` is an orphan branch that gets rebuilt — a force-push would
/// make a fast-forward-only pull fail permanently and stall ingestion on a
/// stale commit without any obvious symptom.
pub async fn sync_wiki_repo(repo_url: &str, branch: &str, path: &str) -> Result<(), BoxError> {
    let target = Path::new(path);

    if !is_git_repo(target) {
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        info!("Cloning {repo_url} ({branch}) into {path}");
        let out = tokio::process::Command::new("git")
            .args([
                "clone",
                "--branch",
                branch,
                "--single-branch",
                "--depth",
                "1",
                repo_url,
                path,
            ])
            .output()
            .await?;
        if !out.status.success() {
            return Err(
                format!("git clone failed: {}", String::from_utf8_lossy(&out.stderr)).into(),
            );
        }
        return Ok(());
    }

    let fetch = tokio::process::Command::new("git")
        .args(["fetch", "--depth", "1", "origin", branch])
        .current_dir(path)
        .output()
        .await?;
    if !fetch.status.success() {
        return Err(format!(
            "git fetch failed: {}",
            String::from_utf8_lossy(&fetch.stderr)
        )
        .into());
    }

    let reset = tokio::process::Command::new("git")
        .args(["reset", "--hard", &format!("origin/{branch}")])
        .current_dir(path)
        .output()
        .await?;
    if !reset.status.success() {
        return Err(format!(
            "git reset failed: {}",
            String::from_utf8_lossy(&reset.stderr)
        )
        .into());
    }

    info!(
        "Wiki synced to origin/{branch}: {}",
        String::from_utf8_lossy(&reset.stdout).trim()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_whether_a_path_is_a_git_repo() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!is_git_repo(dir.path()), "empty dir is not a repo");
        std::fs::create_dir(dir.path().join(".git")).unwrap();
        assert!(is_git_repo(dir.path()), "dir with .git is a repo");
    }
}
