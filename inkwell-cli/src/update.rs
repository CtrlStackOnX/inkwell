//! Self-updater for `inkwell` (`inkwell update [--check | --rollback | --version <tag>]`).
//!
//! Downloads prebuilt release bundles from GitHub Releases, verifies SHA-256 against
//! `SHA256SUMS`, extracts into `~/.local/share/inkwell/versions/<tag>/`, and atomically
//! swaps `~/.local/share/inkwell/current`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const REPO: &str = "ash-eriga/inkwell";
const CURRENT_VERSION: &str = concat!("v", env!("CARGO_PKG_VERSION"));
const ASSET_SUFFIX: &str = "linux-x86_64-cuda12.tar.gz";

/// Reject release tags that could escape `versions/<tag>` or be read as a flag:
/// empty strings, `.`, `..`, dotfiles, and anything starting with `-`.
fn validate_tag(tag: &str) -> Result<(), String> {
    let unsafe_tag = tag.is_empty()
        || tag.starts_with('.')
        || tag.starts_with('-')
        || !tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if unsafe_tag {
        return Err(format!("unsafe release tag: {tag}"));
    }
    Ok(())
}

/// Parse a release tag like `v0.1.2` into `(major, minor, patch)`.
///
/// A leading `v` and any `-rc1` / `+build` suffix are ignored. `None` when the
/// tag is not a plain numeric version, so a hand-made tag never produces a
/// bogus "update available".
fn parse_semver(tag: &str) -> Option<(u64, u64, u64)> {
    let core = tag.trim().trim_start_matches('v');
    let core = core.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// `--check` verdict comparing the running build with the newest release.
///
/// A locally built binary can be *newer* than the latest release; that must not
/// be reported as an available update, because `inkwell update` would then
/// offer to downgrade it.
fn check_message(current: &str, latest: &str) -> String {
    match (parse_semver(current), parse_semver(latest)) {
        (Some(cur), Some(lat)) if cur == lat => {
            format!("inkwell {current} is up to date (latest release: {latest}).")
        }
        (Some(cur), Some(lat)) if cur > lat => format!(
            "inkwell {current} is newer than the latest release ({latest}); nothing to do."
        ),
        _ => format!("Update available: {current} -> {latest} (run 'inkwell update')"),
    }
}

/// What `inkwell update` was asked to do. Exactly one action per run.
#[derive(Debug, Clone, PartialEq, Eq)]
enum UpdateAction {
    /// No action flag: download and install the newest release.
    Install,
    /// `--check`: report whether a newer release exists.
    Check,
    /// `--rollback`: switch back to the previously installed version.
    Rollback,
    /// `--refresh-wrapper`: rewrite the launcher for the active version.
    RefreshWrapper,
    /// `--version <tag>`: install one specific release tag.
    InstallTag(String),
}

impl UpdateAction {
    /// The flag a user typed for this action, for "mutually exclusive" errors.
    const fn flag(&self) -> &'static str {
        match self {
            Self::Install => "the default install",
            Self::Check => "--check",
            Self::Rollback => "--rollback",
            Self::RefreshWrapper => "--refresh-wrapper",
            Self::InstallTag(_) => "--version",
        }
    }
}

/// Record `action`, refusing a second one: `update` performs exactly one action.
fn exclusive_action(chosen: &mut Option<UpdateAction>, action: UpdateAction) -> Result<(), String> {
    if let Some(previous) = chosen {
        return Err(format!(
            "{} and {} are mutually exclusive; pass at most one update action",
            previous.flag(),
            action.flag()
        ));
    }
    *chosen = Some(action);
    Ok(())
}

const UPDATE_HELP: &str = "\
Usage: inkwell update [--check | --rollback | --refresh-wrapper | --version <tag>]\n\
\n\
Options:\n\
  --check            Check for a newer release without installing\n\
  --rollback         Switch back to the previously installed version\n\
  --refresh-wrapper  Rewrite ~/.local/bin/inkwell for the active version\n\
  --version <tag>    Install a specific release tag (e.g. v0.1.2)";

/// Parse `update` arguments. `Ok(None)` means `--help` was printed.
fn parse_update_args(
    args: std::vec::IntoIter<String>,
) -> Result<Option<UpdateAction>, crate::CliError> {
    let mut cursor = crate::Argv::new(args);
    let mut chosen: Option<UpdateAction> = None;
    while let Some(arg) = cursor.advance() {
        let action = match arg.as_str() {
            "--check" => UpdateAction::Check,
            "--rollback" => UpdateAction::Rollback,
            "--refresh-wrapper" => UpdateAction::RefreshWrapper,
            "--version" => {
                // `--version=v0.1.3` and `--version v0.1.3` are equivalent.
                let raw = cursor.value("--version")?;
                // A tag never starts with '-': that is a swallowed flag, i.e. a
                // missing value, not a release to install.
                if raw.starts_with('-') {
                    return Err(crate::CliError::usage(format!(
                        "invalid value for --version: {raw}"
                    )));
                }
                let tag = if raw.starts_with('v') {
                    raw
                } else {
                    format!("v{raw}")
                };
                // A tag the user typed is a usage mistake (exit 2), not a
                // runtime failure: reject it before any network access.
                validate_tag(&tag).map_err(crate::CliError::usage)?;
                UpdateAction::InstallTag(tag)
            }
            "-h" | "--help" => {
                cursor.no_value("--help")?;
                println!("{UPDATE_HELP}");
                return Ok(None);
            }
            other => {
                return Err(crate::CliError::usage(format!(
                    "unknown option for update: {other}"
                )));
            }
        };
        // Switches never take a value: `--check=1` is a typo, not a request.
        if !matches!(action, UpdateAction::InstallTag(_)) {
            cursor.no_value(&arg)?;
        }
        exclusive_action(&mut chosen, action).map_err(crate::CliError::usage)?;
    }
    Ok(Some(chosen.unwrap_or(UpdateAction::Install)))
}

/// Entry point for `inkwell update [--check | --rollback | --refresh-wrapper | --version <tag>]`.
pub fn run_update(args: std::vec::IntoIter<String>) -> Result<(), crate::CliError> {
    let Some(action) = parse_update_args(args)? else {
        return Ok(());
    };
    // `--check` only reads the remote tag: it must work on a host without HOME
    // (a container, a bare `env -i`), so resolve the data root after this.
    if needs_data_root(&action) {
        return run_action(&action, &data_root()?);
    }
    run_check()
}

/// Whether `action` touches `~/.local/share/inkwell` and needs a resolvable root.
const fn needs_data_root(action: &UpdateAction) -> bool {
    !matches!(action, UpdateAction::Check)
}

/// Report whether a newer release exists. Reads nothing from disk.
fn run_check() -> Result<(), crate::CliError> {
    let tag = fetch_latest_tag()?;
    validate_tag(&tag)?;
    println!("{}", check_message(CURRENT_VERSION, &tag));
    Ok(())
}

/// Perform `action` against the install root `root`.
fn run_action(action: &UpdateAction, root: &Path) -> Result<(), crate::CliError> {
    match action {
        UpdateAction::RefreshWrapper => {
            let wrapper = write_wrapper(root)?;
            println!("Refreshed inkwell wrapper ({}).", wrapper.display());
            Ok(())
        }
        UpdateAction::Rollback => rollback(root).map_err(crate::CliError::runtime),
        // `--check` never reaches here (it needs no root), but report the same
        // verdict rather than panicking if the dispatch ever changes.
        UpdateAction::Check => run_check(),
        UpdateAction::Install => install_release(root, None),
        UpdateAction::InstallTag(tag) => install_release(root, Some(tag.clone())),
    }
}


/// Refuse a host that has no prebuilt bundle before any download starts.
///
/// Release assets are named `inkwell-<tag>-linux-x86_64-cuda12.tar.gz`, so any
/// other host would otherwise fail with a bare `curl` 404 for an asset that was
/// never built (`macos/aarch64` has no bundle at all).
fn check_platform(os: &str, arch: &str) -> Result<(), String> {
    if (os, arch) == ("linux", "x86_64") {
        return Ok(());
    }
    Err(format!(
        "no prebuilt release bundle for {os}/{arch} (supported: linux/x86_64)"
    ))
}

/// Install `tag`, or the newest release when `tag` is `None`.
fn install_release(root: &Path, tag: Option<String>) -> Result<(), crate::CliError> {
    check_platform(std::env::consts::OS, std::env::consts::ARCH)?;
    let tag = if let Some(tag) = tag {
        tag
    } else {
        // A hand-made remote tag still has to stay inside `versions/`.
        let latest = fetch_latest_tag()?;
        validate_tag(&latest)?;
        latest
    };
    if tag == CURRENT_VERSION && root.join("versions").join(&tag).join("inkwell").is_file() {
        println!("inkwell {CURRENT_VERSION} is already up to date.");
        return Ok(());
    }
    let dest = fetch_and_activate(root, &tag)?;
    println!("Updated inkwell to {tag} ({}).", dest.display());
    Ok(())
}

/// Download and SHA-256 verify release `tag`, extract it into `versions/<tag>`,
/// then point `current` and the wrapper at it. Returns the installed directory.
fn fetch_and_activate(root: &Path, tag: &str) -> Result<PathBuf, crate::CliError> {
    let asset = format!("inkwell-{tag}-{ASSET_SUFFIX}");
    let base_url = format!("https://github.com/{REPO}/releases/download/{tag}");
    // Pid-scoped inside StagingDir::create, so a concurrent run keeps its own.
    let staging = StagingDir::create(&root.join("staging").join(tag))?;

    let tarball = staging.path().join(&asset);
    let sums = staging.path().join("SHA256SUMS");

    println!("Downloading {asset}...");
    download_file(&format!("{base_url}/{asset}"), &tarball, Progress::Show)?;
    download_file(&format!("{base_url}/SHA256SUMS"), &sums, Progress::Quiet)?;

    println!("Verifying SHA-256...");
    verify_sha256(&tarball, &sums, &asset)?;

    let versions = root.join("versions");
    fs::create_dir_all(&versions)
        .map_err(|e| format!("failed to create {}: {e}", versions.display()))?;
    let dest = versions.join(tag);
    let tmp_dest = versions.join(format!(".{tag}.tmp-{}", std::process::id()));
    let backup_dest = versions.join(format!(".{tag}.old-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dest);
    let _ = fs::remove_dir_all(&backup_dest);
    fs::create_dir_all(&tmp_dest)
        .map_err(|e| format!("failed to create {}: {e}", tmp_dest.display()))?;

    let status = Command::new("tar")
        .args(["-xzf"])
        .arg(&tarball)
        .args(["-C"])
        .arg(&tmp_dest)
        .status()
        .map_err(|e| format!("failed to run tar: {e}"))?;
    if !status.success() {
        let _ = fs::remove_dir_all(&tmp_dest);
        return Err(crate::CliError::Runtime("failed to extract release archive".to_owned()));
    }
    if !tmp_dest.join("inkwell").is_file() {
        let _ = fs::remove_dir_all(&tmp_dest);
        return Err(crate::CliError::Runtime(
            "invalid release archive: missing inkwell binary".to_owned(),
        ));
    }

    // The verified bundle is complete before it appears at versions/<tag>.
    // Keep any prior install in a backup until the replacement rename succeeds.
    if dest.exists() {
        if let Err(e) = fs::rename(&dest, &backup_dest) {
            // The new bundle is still only a temp dir: drop it so a failed
            // install does not leave a half-installed versions/ entry behind.
            let _ = fs::remove_dir_all(&tmp_dest);
            return Err(crate::CliError::Runtime(format!(
                "failed to move aside existing install: {e}"
            )));
        }
    }
    if let Err(e) = fs::rename(&tmp_dest, &dest) {
        if backup_dest.exists() {
            let _ = fs::rename(&backup_dest, &dest);
        }
        let _ = fs::remove_dir_all(&tmp_dest);
        return Err(crate::CliError::Runtime(format!(
            "failed to install verified release: {e}"
        )));
    }
    let _ = fs::remove_dir_all(&backup_dest);

    atomic_swap_current(root, &PathBuf::from("versions").join(tag))?;
    // `current` already points at the new version: a wrapper failure must not
    // turn a successful update into an exit 1.
    refresh_wrapper_or_warn(root);
    drop(staging);
    prune_old_versions(root, tag);
    Ok(dest)
}

/// Refresh the launcher, downgrading a failure to a warning with the exact
/// command that repairs it. Used after `current` has already been swapped, when
/// aborting would leave a working install and a confusing non-zero exit.
fn refresh_wrapper_or_warn(root: &Path) {
    let shown = bin_wrapper_path()
        .map_or_else(|_| "~/.local/bin/inkwell".to_owned(), |p| p.display().to_string());
    if let Err(e) = refresh_wrapper(root) {
        eprintln!(
            "warning: the new version is active but the launcher at {shown} could not be rewritten: {e}"
        );
        eprintln!("warning: run 'inkwell update --refresh-wrapper' to retry");
    }
}

/// Number of a finished `curl` run, or a readable stand-in for a signal.
fn exit_code_label(status: std::process::ExitStatus) -> String {
    status
        .code()
        .map_or_else(|| "killed by signal".to_owned(), |c| c.to_string())
}

/// Spawn failure for `curl`: a missing binary gets its own install hint instead
/// of a bare "No such file or directory".
fn curl_spawn_error(e: &std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::NotFound {
        "curl is not installed; install curl (e.g. `sudo apt install curl`) and retry".to_owned()
    } else {
        format!("failed to run curl: {e}")
    }
}

/// Failure message for a finished `curl` run: what failed, the exit status, and
/// curl's own stderr when it was captured.
fn curl_failure(
    what: &str,
    url: &str,
    status: std::process::ExitStatus,
    stderr: &str,
) -> String {
    let detail = stderr.trim();
    let suffix = if detail.is_empty() {
        String::new()
    } else {
        format!(": {detail}")
    };
    format!(
        "{what} failed for {url} (curl exit status {}){suffix}",
        exit_code_label(status)
    )
}

/// Append `separator` and the current pid to `base`.
///
/// Every temporary path the updater touches lives under `~/.local/share/inkwell`,
/// which two concurrent `inkwell update` runs share. Pid-scoping keeps one run
/// from deleting another run's in-flight tarball or half-written symlink.
fn pid_scoped(base: &Path, separator: &str) -> PathBuf {
    let mut name = base.as_os_str().to_os_string();
    name.push(separator);
    name.push(std::process::id().to_string());
    PathBuf::from(name)
}

/// Staging directory that deletes itself on drop, so a failed download or a
/// SHA-256 mismatch leaves no half-verified artifacts behind.
struct StagingDir(PathBuf);

impl StagingDir {
    /// Create the pid-scoped staging directory under `base`.
    fn create(base: &Path) -> Result<Self, String> {
        let path = pid_scoped(base, "-");
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).map_err(|e| format!("failed to create staging dir: {e}"))?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\''"))
}

fn home_dir() -> Result<PathBuf, String> {
    std::env::var("HOME")
        .map(PathBuf::from)
        .map_err(|_| "HOME environment variable is not set".to_owned())
}

fn data_root() -> Result<PathBuf, String> {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return Ok(PathBuf::from(xdg).join("inkwell"));
        }
    }
    Ok(home_dir()?.join(".local/share/inkwell"))
}

fn bin_wrapper_path() -> Result<PathBuf, String> {
    Ok(home_dir()?.join(".local/bin/inkwell"))
}

fn fetch_latest_tag() -> Result<String, String> {
    let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--connect-timeout",
            "10",
            "--max-time",
            "30",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: inkwell-updater",
            &url,
        ])
        .output()
        .map_err(|e| curl_spawn_error(&e))?;
    if !out.status.success() {
        return Err(curl_failure(
            "latest release query",
            &url,
            out.status,
            &String::from_utf8_lossy(&out.stderr),
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("invalid GitHub API response: {e}"))?;
    val.get("tag_name")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
        .ok_or_else(|| "missing tag_name in GitHub release response".to_owned())
}

/// Whether `curl` draws its progress meter while downloading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Progress {
    /// Multi-GB bundle: the meter is the only feedback the user gets.
    Show,
    /// Small metadata file: a meter would be noise.
    Quiet,
}

fn download_file(url: &str, dst: &Path, progress: Progress) -> Result<(), String> {
    let mut cmd = Command::new("curl");
    if progress == Progress::Show {
        cmd.arg("-fL#");
    } else {
        cmd.arg("-fsSL");
    }
    cmd.args(["--connect-timeout", "15", "--speed-limit", "1024", "--speed-time", "60", "-o"])
        .arg(dst)
        .arg(url);
    if progress == Progress::Show {
        // A multi-GB bundle needs its progress meter on the terminal, so stderr
        // stays inherited here; curl's own error is then already visible above.
        let status = cmd.status().map_err(|e| curl_spawn_error(&e))?;
        if status.success() {
            return Ok(());
        }
        return Err(format!(
            "{} (curl's own message is on stderr above)",
            curl_failure("download", url, status, "")
        ));
    }
    let out = cmd.output().map_err(|e| curl_spawn_error(&e))?;
    if out.status.success() {
        return Ok(());
    }
    Err(curl_failure(
        "download",
        url,
        out.status,
        &String::from_utf8_lossy(&out.stderr),
    ))
}

fn verify_sha256(tarball: &Path, sums_path: &Path, asset_name: &str) -> Result<(), String> {
    let sums =
        fs::read_to_string(sums_path).map_err(|e| format!("failed to read SHA256SUMS: {e}"))?;
    let expected = sums
        .lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            let hash = parts.next()?;
            let name = parts.next()?.trim_start_matches('*');
            (name == asset_name).then(|| hash.to_ascii_lowercase())
        })
        .ok_or_else(|| format!("entry for {asset_name} not found in SHA256SUMS"))?;

    // Pure-Rust digest: `sha256sum` is not installed on every target host.
    let actual = crate::models::sha256_file(tarball)?;
    if actual != expected {
        return Err(format!(
            "SHA-256 mismatch for {asset_name}: expected {expected}, got {actual}"
        ));
    }
    Ok(())
}

fn atomic_swap_current(root: &Path, target_rel: &Path) -> Result<(), String> {
    // Pid-scoped: a concurrent run must not remove or replace this link between
    // the symlink() and the rename() below. Created next to `current` so the
    // rename stays on one filesystem and is atomic.
    let tmp_link = pid_scoped(&root.join(".current.tmp"), ".");
    let current = root.join("current");
    let _ = fs::remove_file(&tmp_link);
    #[cfg(unix)]
    let swapped = std::os::unix::fs::symlink(target_rel, &tmp_link);
    #[cfg(not(unix))]
    let swapped: std::io::Result<()> = Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "atomic symlink swap is only implemented on unix",
    ));
    if let Err(e) = swapped {
        // A partial symlink must not survive to confuse the next run.
        let _ = fs::remove_file(&tmp_link);
        return Err(format!("failed to create symlink: {e}"));
    }
    if let Err(e) = fs::rename(&tmp_link, &current) {
        let _ = fs::remove_file(&tmp_link);
        return Err(format!("failed to swap current symlink: {e}"));
    }
    Ok(())
}

fn wrapper_script(root: &Path) -> String {
    let root_s = sh_quote(&root.join("current").to_string_lossy());
    format!(
        "#!/usr/bin/env sh\n\
         set -eu\n\
         ROOT={root_s}\n\
         CUDA_LIB=\"\"\n\
         try_cuda_dir() {{\n\
           if [ -z \"$CUDA_LIB\" ] && [ -n \"$1\" ] && [ -f \"$1/libcudart.so.12\" ]; then\n\
             CUDA_LIB=\"$1\"\n\
           fi\n\
         }}\n\
         if [ -n \"${{INKWELL_CUDA_HOME:-}}\" ]; then\n\
           try_cuda_dir \"$INKWELL_CUDA_HOME/lib64\"\n\
           try_cuda_dir \"$INKWELL_CUDA_HOME/targets/x86_64-linux/lib\"\n\
           try_cuda_dir \"$INKWELL_CUDA_HOME\"\n\
         fi\n\
         if [ -n \"${{CUDA_HOME:-}}\" ]; then\n\
           try_cuda_dir \"$CUDA_HOME/lib64\"\n\
           try_cuda_dir \"$CUDA_HOME/targets/x86_64-linux/lib\"\n\
           try_cuda_dir \"$CUDA_HOME\"\n\
         fi\n\
         for d in \\\n\
           /usr/local/cuda/lib64 \\\n\
           /usr/local/cuda/targets/x86_64-linux/lib \\\n\
           /usr/local/cuda-12*/lib64 \\\n\
           /usr/local/cuda-12*/targets/x86_64-linux/lib \\\n\
           /opt/cuda/lib64 \\\n\
           /opt/cuda/targets/x86_64-linux/lib\n\
         do\n\
           try_cuda_dir \"$d\"\n\
         done\n\
         if [ -n \"${{HOME:-}}\" ]; then\n\
           try_cuda_dir \"$HOME/lfm-gtx1060-bench/cuda-12.6/lib64\"\n\
         fi\n\
         export LD_LIBRARY_PATH=\"$ROOT/lib${{CUDA_LIB:+:$CUDA_LIB}}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\"\n\
         export GGML_PASCAL_GRAPHS=\"${{GGML_PASCAL_GRAPHS:-1}}\"\n\
         export INKWELL_PREFILL_CHUNK=\"${{INKWELL_PREFILL_CHUNK:-1024}}\"\n\
         exec \"$ROOT/inkwell\" \"$@\"\n"
    )
}

fn write_wrapper_to(root: &Path, wrapper: &Path) -> Result<(), String> {
    if let Some(parent) = wrapper.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let script = wrapper_script(root);
    // The pid keeps two concurrent `inkwell update` runs from sharing a temp file.
    let tmp = PathBuf::from(format!("{}.tmp.{}", wrapper.display(), std::process::id()));
    fs::write(&tmp, script).map_err(|e| format!("failed to write wrapper: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("failed to chmod wrapper: {e}"))?;
    }
    fs::rename(&tmp, wrapper).map_err(|e| format!("failed to install wrapper: {e}"))?;
    Ok(())
}

fn write_wrapper(root: &Path) -> Result<PathBuf, String> {
    let wrapper = bin_wrapper_path()?;
    write_wrapper_to(root, &wrapper)?;
    Ok(wrapper)
}

/// Ask the newly activated binary to write its own wrapper so updates pick up
/// new launcher env defaults and CUDA search paths rather than stamping the
/// old binary's template. Falls back to the current binary's template when the
/// target release does not support `--refresh-wrapper` (e.g. rollback to v0.1.0).
fn refresh_wrapper_to(root: &Path, wrapper: &Path) -> Result<(), String> {
    let current = root.join("current");
    let bin = current.join("inkwell");
    let lib = current.join("lib");
    let ld_path = match std::env::var_os("LD_LIBRARY_PATH") {
        Some(existing) if !existing.is_empty() => {
            let mut joined = lib.into_os_string();
            joined.push(":");
            joined.push(existing);
            joined
        }
        _ => lib.into_os_string(),
    };
    if let Ok(output) = Command::new(&bin)
        .args(["update", "--refresh-wrapper"])
        .env("LD_LIBRARY_PATH", ld_path)
        .output()
    {
        if output.status.success() {
            return Ok(());
        }
    }
    write_wrapper_to(root, wrapper)
}

fn refresh_wrapper(root: &Path) -> Result<(), String> {
    let wrapper = bin_wrapper_path()?;
    refresh_wrapper_to(root, &wrapper)
}

/// Every version directory under `versions/`, newest first.
///
/// Shared by `--rollback` and prune so both agree on what counts as an
/// installed version and on the mtime ordering.
///
/// Hidden directories are skipped: `fetch_and_activate` extracts into
/// `.versions/.{tag}.tmp-<pid>` and parks a replaced install in
/// `.{tag}.old-<pid>`. Those are transient, may hold a half-extracted binary,
/// and are newer than every real install, so counting them would point
/// `current` at a partial directory or make prune delete the real target.
fn version_dirs(versions_dir: &Path) -> Result<Vec<(std::time::SystemTime, String)>, String> {
    let entries = fs::read_dir(versions_dir)
        .map_err(|e| format!("failed to read {}: {e}", versions_dir.display()))?;
    let mut list: Vec<(std::time::SystemTime, String)> = Vec::new();
    for entry in entries.flatten() {
        if !entry.path().is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_transient_name(&name) {
            continue;
        }
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        list.push((mtime, name));
    }
    list.sort_by_key(|(mtime, _)| std::cmp::Reverse(*mtime));
    Ok(list)
}

/// Transient entries the updater creates under `versions/`: hidden names
/// (`.{tag}.tmp-<pid>`, `.{tag}.old-<pid>`), whatever the caller built the list
/// from. Defense in depth for the two consumers below.
fn is_transient_name(name: &str) -> bool {
    name.starts_with('.')
}

/// Version `--rollback` switches to: the newest installed tag that is not the
/// one `current` already points at.
fn pick_rollback_target(
    installed: &[(std::time::SystemTime, String)],
    current: Option<&str>,
) -> Option<String> {
    installed
        .iter()
        .filter(|(_, name)| !is_transient_name(name) && Some(name.as_str()) != current)
        .max_by_key(|(mtime, _)| *mtime)
        .map(|(_, name)| name.clone())
}

fn rollback(root: &Path) -> Result<(), String> {
    let versions_dir = root.join("versions");
    let current = root.join("current");
    // A missing `versions/` means this install never came from the updater:
    // say so instead of implying a version exists but is unusable.
    if !versions_dir.is_dir() {
        return Err(format!(
            "no versions directory at {}; nothing has been installed by 'inkwell update' yet, so there is no version to roll back to",
            versions_dir.display()
        ));
    }
    let cur_name = fs::read_link(&current)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));

    let installed: Vec<(std::time::SystemTime, String)> = version_dirs(&versions_dir)?
        .into_iter()
        // A directory without the binary is a leftover, not a rollback target.
        .filter(|(_, name)| versions_dir.join(name).join("inkwell").is_file())
        .collect();
    let Some(prev) = pick_rollback_target(&installed, cur_name.as_deref()) else {
        return Err("no previous version installed to roll back to".to_owned());
    };
    atomic_swap_current(root, &PathBuf::from("versions").join(&prev))?;
    // The rollback already happened; a wrapper failure is a warning, not a
    // failed rollback.
    refresh_wrapper_or_warn(root);
    println!("Rolled back inkwell to {prev}.");
    Ok(())
}

fn prune_old_versions(root: &Path, keep_tag: &str) {
    let versions_dir = root.join("versions");
    let Ok(list) = version_dirs(&versions_dir) else {
        return;
    };
    for name in versions_to_prune(&list, keep_tag) {
        let _ = fs::remove_dir_all(versions_dir.join(name));
    }
}

/// Versions to delete: everything except `keep_tag` and exactly one other
/// version, so a rollback target always survives.
///
/// Counting "two kept entries" instead leaves the just-installed tag plus up to
/// two others whenever `keep_tag` is not the newest on disk.
fn versions_to_prune(list: &[(std::time::SystemTime, String)], keep_tag: &str) -> Vec<String> {
    let mut sorted: Vec<&(std::time::SystemTime, String)> = list.iter().collect();
    sorted.sort_by_key(|(mtime, _)| std::cmp::Reverse(*mtime));
    let mut delete = Vec::new();
    let mut kept_previous = 0usize;
    for (_, name) in sorted {
        // Transient `.{tag}.tmp-*` / `.{tag}.old-*` entries are not versions:
        // they must not occupy the "one previous version" slot either.
        if is_transient_name(name) {
            continue;
        }
        if name == keep_tag {
            continue;
        }
        if kept_previous < 1 {
            kept_previous += 1;
            continue;
        }
        delete.push(name.clone());
    }
    delete
}

#[cfg(test)]
mod tests {
    use super::{
        check_message, check_platform, curl_failure, exclusive_action, exit_code_label,
        needs_data_root, parse_semver, pid_scoped, pick_rollback_target, refresh_wrapper_to,
        sh_quote, validate_tag, verify_sha256, version_dirs, versions_to_prune, wrapper_script,
        StagingDir, UpdateAction,
    };
    use crate::test_support::TempDir;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::{Duration, UNIX_EPOCH};

    /// Create `versions/<name>` holding a placeholder binary.
    fn fake_install(versions: &Path, name: &str) {
        let dir = versions.join(name);
        fs::create_dir_all(&dir).expect("create version dir");
        fs::write(dir.join("inkwell"), b"").expect("write placeholder binary");
    }

    #[test]
    fn semver_tags_compare_numerically() {
        assert_eq!(parse_semver("v0.1.2"), Some((0, 1, 2)));
        assert_eq!(parse_semver("0.1.2"), Some((0, 1, 2)));
        assert_eq!(parse_semver("v1.12.3-rc1"), Some((1, 12, 3)));
        assert_eq!(parse_semver("v1.12.3+build"), Some((1, 12, 3)));
        for junk in ["", "v", "v0.1", "v0.1.2.3", "vnightly", "v0.x.2"] {
            assert_eq!(parse_semver(junk), None, "{junk:?}");
        }

        // A locally built newer binary must not be offered a downgrade.
        let msg = check_message("v0.1.3", "v0.1.2");
        assert!(msg.contains("newer than the latest release"), "got: {msg}");
        assert!(!msg.contains("Update available"), "got: {msg}");

        let msg = check_message("v0.1.2", "v0.1.2");
        assert!(msg.contains("is up to date"), "got: {msg}");

        let msg = check_message("v0.1.2", "v0.1.10");
        assert!(msg.contains("Update available"), "got: {msg}");
        assert!(msg.contains("v0.1.10"), "got: {msg}");
    }

    /// Run `exclusive_action` over a sequence, as the argument parser does.
    fn choose(actions: &[UpdateAction]) -> Result<Option<UpdateAction>, String> {
        let mut chosen = None;
        for action in actions {
            exclusive_action(&mut chosen, action.clone())?;
        }
        Ok(chosen)
    }

    #[test]
    fn update_actions_are_mutually_exclusive() {
        assert!(choose(&[]).expect("no action is valid").is_none());
        assert_eq!(
            choose(&[UpdateAction::Check]).expect("one action"),
            Some(UpdateAction::Check)
        );
        assert_eq!(
            choose(&[UpdateAction::InstallTag("v0.1.2".to_owned())]).expect("one action"),
            Some(UpdateAction::InstallTag("v0.1.2".to_owned()))
        );

        let err = choose(&[UpdateAction::Check, UpdateAction::Rollback])
            .expect_err("--check with --rollback");
        assert!(err.contains("mutually exclusive"), "got: {err}");
        let err = choose(&[UpdateAction::Rollback, UpdateAction::RefreshWrapper])
            .expect_err("--rollback with --refresh-wrapper");
        assert!(err.contains("--rollback and --refresh-wrapper"), "got: {err}");
        let err = choose(&[
            UpdateAction::Check,
            UpdateAction::InstallTag("v0.1.2".to_owned()),
        ])
        .expect_err("--check with --version");
        assert!(err.contains("--check and --version"), "got: {err}");

        // A rejected second action must leave the first one recorded.
        let mut chosen = Some(UpdateAction::Check);
        assert!(exclusive_action(&mut chosen, UpdateAction::Rollback).is_err());
        assert_eq!(chosen, Some(UpdateAction::Check));
    }

    #[test]
    fn platform_check_accepts_linux_x86_64_and_names_what_it_supports() {
        assert!(check_platform("linux", "x86_64").is_ok());
        for (os, arch) in [
            ("linux", "aarch64"),
            ("macos", "aarch64"),
            ("macos", "x86_64"),
            ("windows", "x86_64"),
        ] {
            let err = check_platform(os, arch).expect_err("no bundle is built for this host");
            assert_eq!(
                err,
                format!("no prebuilt release bundle for {os}/{arch} (supported: linux/x86_64)")
            );
        }
    }

    #[test]
    fn prune_never_spends_the_previous_version_slot_on_a_temp_dir() {
        // A killed install leaves `.v0.1.4.tmp-<pid>` behind; it is newer than
        // every real install, so counting it as a version made prune keep it as
        // the single previous version and delete both real installs.
        let dir = TempDir::new("update-prune-temp");
        let root = dir.to_path_buf();
        let versions = root.join("versions");
        fake_install(&versions, "v0.1.2");
        fake_install(&versions, "v0.1.3");
        fake_install(&versions, ".v0.1.4.tmp-99");
        fake_install(&versions, "v0.1.4");

        super::prune_old_versions(&root, "v0.1.4");

        assert!(versions.join("v0.1.4").is_dir(), "the new install survives");
        let previous = ["v0.1.2", "v0.1.3"]
            .iter()
            .filter(|name| versions.join(name).is_dir())
            .count();
        assert_eq!(
            previous, 1,
            "exactly one real previous version must survive for --rollback"
        );
        assert!(
            versions.join(".v0.1.4.tmp-99").is_dir(),
            "a transient dir is not a version: prune must not account for it"
        );
    }

    #[test]
    fn prune_keeps_current_plus_one_previous_version() {
        let at = |secs: u64| UNIX_EPOCH + Duration::from_secs(secs);
        let list = vec![
            (at(4), "v4".to_owned()),
            (at(3), "v3".to_owned()),
            (at(2), "v2".to_owned()),
            (at(1), "v1".to_owned()),
        ];
        // Keeping the newest: the previous version survives, older ones go.
        assert_eq!(versions_to_prune(&list, "v4"), ["v2", "v1"]);

        // Keeping an older tag: it survives as well, but at most one other.
        let mut deleted = versions_to_prune(&list, "v1");
        deleted.sort();
        assert_eq!(deleted, ["v2", "v3"]);

        // Nothing else installed: nothing to delete.
        let single = vec![(at(1), "v1".to_owned())];
        assert_eq!(versions_to_prune(&single, "v1"), Vec::<String>::new());
    }

    #[test]
    fn verify_sha256_checks_the_named_asset_without_shelling_out() {
        let base = TempDir::new("verify");
        let tarball = base.join("inkwell.tar.gz");
        fs::write(&tarball, b"abc").expect("write tarball");
        let sums = base.join("SHA256SUMS");
        fs::write(
            &sums,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  inkwell.tar.gz\n",
        )
        .expect("write sums");

        assert!(verify_sha256(&tarball, &sums, "inkwell.tar.gz").is_ok());
        let err = verify_sha256(&tarball, &sums, "other.tar.gz")
            .expect_err("missing entry must be rejected");
        assert!(err.contains("not found in SHA256SUMS"), "got: {err}");

        fs::write(
            &sums,
            "0000000000000000000000000000000000000000000000000000000000000000  inkwell.tar.gz\n",
        )
        .expect("rewrite sums");
        let err = verify_sha256(&tarball, &sums, "inkwell.tar.gz")
            .expect_err("hash mismatch must be rejected");
        assert!(err.contains("SHA-256 mismatch"), "got: {err}");
    }

    #[test]
    fn validate_tag_rejects_path_separators() {
        assert!(validate_tag("v0.1.0").is_ok());
        assert!(validate_tag("../v0.1.0").is_err());
        assert!(validate_tag("v0.1.0/evil").is_err());
        assert!(validate_tag("").is_err());
    }

    #[test]
    fn validate_tag_rejects_dots_and_leading_dash() {
        for bad in [".", "..", "-v0.1.0", "--rollback", ".hidden", "..."] {
            assert!(validate_tag(bad).is_err(), "{bad:?} must be rejected");
        }
        for good in ["v0.1.2", "v0.1.2-rc1", "0.1.2", "v1_0"] {
            assert!(validate_tag(good).is_ok(), "{good:?} must be accepted");
        }
    }

    #[test]
    fn staging_dir_removes_itself_on_drop() {
        let base = TempDir::new("staging");
        let path = {
            let staging = StagingDir::create(&base.join("v0.0.1")).expect("create staging dir");
            let path = staging.path().to_path_buf();
            assert!(path.is_dir());
            fs::write(path.join("SHA256SUMS"), b"x").expect("write staging file");
            path
        };
        assert!(!path.exists(), "staging dir must be removed on drop");
    }

    #[test]
    fn temp_paths_are_pid_scoped() {
        let pid = std::process::id().to_string();
        let base = PathBuf::from("/data");
        assert_eq!(
            pid_scoped(&base.join(".current.tmp"), "."),
            PathBuf::from(format!("/data/.current.tmp.{pid}")),
            "the swap link must carry the pid"
        );
        assert_eq!(
            pid_scoped(&base.join("staging").join("v0.1.2"), "-"),
            PathBuf::from(format!("/data/staging/v0.1.2-{pid}")),
            "the staging dir must carry the pid"
        );

        let tmp = TempDir::new("pid");
        let tag_dir = tmp.join("staging").join("v0.1.2");
        let staging = StagingDir::create(&tag_dir).expect("create staging dir");
        assert_eq!(
            staging.path(),
            tag_dir.with_file_name(format!("v0.1.2-{pid}"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn atomic_swap_current_points_at_the_target_and_leaves_no_temp_link() {
        let base = TempDir::new("swap");
        let root = base.join("data");
        fs::create_dir_all(root.join("versions").join("v0.1.2")).expect("create version dir");

        super::atomic_swap_current(&root, Path::new("versions/v0.1.2")).expect("swap current");
        assert_eq!(
            fs::read_link(root.join("current")).expect("read current link"),
            PathBuf::from("versions/v0.1.2")
        );
        assert!(
            !pid_scoped(&root.join(".current.tmp"), ".").exists(),
            "the pid-scoped temp link must not survive the swap"
        );

        // A `current` that cannot be replaced makes rename() fail: the temp link
        // must still be cleaned up instead of being left as an orphan.
        fs::remove_file(root.join("current")).expect("remove current link");
        fs::create_dir_all(root.join("current").join("busy")).expect("create blocking current dir");
        let err = super::atomic_swap_current(&root, Path::new("versions/v0.1.2"))
            .expect_err("swapping onto a non-empty directory must fail");
        assert!(err.contains("failed to swap current symlink"), "got: {err}");
        assert!(
            !pid_scoped(&root.join(".current.tmp"), ".").exists(),
            "a failed swap must not leave a temp symlink behind"
        );
    }

    #[test]
    fn rollback_target_is_the_newest_version_that_is_not_current() {
        let at = |secs: u64| UNIX_EPOCH + Duration::from_secs(secs);
        let list = vec![
            (at(2), "v0.1.2".to_owned()),
            (at(4), "v0.1.4".to_owned()),
            (at(3), "v0.1.3".to_owned()),
            (at(1), "v0.1.1".to_owned()),
        ];
        // Newest first regardless of the order the directory listing produced.
        assert_eq!(
            pick_rollback_target(&list, Some("v0.1.4")),
            Some("v0.1.3".to_owned())
        );
        // The current version is never its own rollback target.
        assert_eq!(
            pick_rollback_target(&list, Some("v0.1.3")),
            Some("v0.1.4".to_owned())
        );
        // Without a readable `current` the newest install wins.
        assert_eq!(
            pick_rollback_target(&list, None),
            Some("v0.1.4".to_owned())
        );

        // Only the current version on disk: nothing to roll back to.
        let single = vec![(at(1), "v0.1.2".to_owned())];
        assert_eq!(pick_rollback_target(&single, Some("v0.1.2")), None);
        assert_eq!(pick_rollback_target(&[], None), None);
    }

    /// A finished `curl` run with `code` as its exit status.
    fn exit_status(code: i32) -> std::process::ExitStatus {
        Command::new("sh")
            .arg("-c")
            .arg(format!("exit {code}"))
            .status()
            .expect("run sh to build an exit status")
    }

    #[test]
    fn exit_code_label_reports_the_status_number() {
        assert_eq!(exit_code_label(exit_status(0)), "0");
        assert_eq!(exit_code_label(exit_status(22)), "22");
    }

    #[cfg(unix)]
    #[test]
    fn exit_code_label_names_a_signal_death() {
        use std::os::unix::process::ExitStatusExt;
        let status = std::process::ExitStatus::from_raw(9);
        assert_eq!(exit_code_label(status), "killed by signal");
    }

    #[test]
    fn curl_failure_names_the_step_url_status_and_stderr() {
        let msg = curl_failure(
            "download",
            "https://example.invalid/inkwell.tar.gz",
            exit_status(22),
            "curl: (22) The requested URL returned error: 404\n",
        );
        assert!(msg.starts_with("download failed for https://example.invalid/"), "got: {msg}");
        assert!(msg.contains("curl exit status 22"), "got: {msg}");
        assert!(msg.ends_with(": curl: (22) The requested URL returned error: 404"), "got: {msg}");

        // Silent stderr must not leave a dangling ": " in the message.
        let quiet = curl_failure("latest release query", "https://example.invalid", exit_status(6), "  \n");
        assert_eq!(
            quiet,
            "latest release query failed for https://example.invalid (curl exit status 6)"
        );
    }

    #[test]
    fn shell_quote_escapes_single_quotes() {
        assert_eq!(sh_quote("/plain/path"), "'/plain/path'");
        assert_eq!(sh_quote("/a'b/c"), "'/a'\''b/c'");
    }

    #[cfg(unix)]
    #[test]
    fn wrapper_resolves_cuda_lib_and_env_defaults() {
        use std::os::unix::fs::PermissionsExt;

        let base = TempDir::new("wrapper");
        let root = base.join("data");
        let current = root.join("current");
        let cuda_space = base.join("cuda with space");
        let cuda_lib = cuda_space.join("lib64");
        let direct_lib = base.join("direct-cuda-lib");
        fs::create_dir_all(&current).expect("create current dir");
        fs::create_dir_all(&cuda_lib).expect("create cuda lib dir");
        fs::create_dir_all(&direct_lib).expect("create direct cuda lib dir");
        fs::write(cuda_lib.join("libcudart.so.12"), b"").expect("touch fake libcudart");
        fs::write(direct_lib.join("libcudart.so.12"), b"").expect("touch direct libcudart");

        let stub = current.join("inkwell");
        fs::write(
            &stub,
            "#!/usr/bin/env sh\nprintf 'LD=%s\\nCHUNK=%s\\nGRAPHS=%s\\nARGS=%s\\n' \"$LD_LIBRARY_PATH\" \"$INKWELL_PREFILL_CHUNK\" \"$GGML_PASCAL_GRAPHS\" \"$*\"\n",
        )
        .expect("write stub binary");
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).expect("chmod stub");

        let wrapper = base.join("inkwell");
        fs::write(&wrapper, wrapper_script(&root)).expect("write wrapper");
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).expect("chmod wrapper");

        // 1. INKWELL_CUDA_HOME with spaces resolves to <dir>/lib64.
        let out = Command::new(&wrapper)
            .arg("--version")
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("INKWELL_CUDA_HOME", &cuda_space)
            .output()
            .expect("run wrapper with spaced INKWELL_CUDA_HOME");
        assert!(
            out.status.success(),
            "wrapper failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let expected_ld = format!(
            "LD={}:{}",
            current.join("lib").display(),
            cuda_lib.display()
        );
        assert!(stdout.contains(&expected_ld), "unexpected stdout: {stdout}");
        assert!(stdout.contains("CHUNK=1024\n"), "unexpected stdout: {stdout}");
        assert!(stdout.contains("GRAPHS=1\n"), "unexpected stdout: {stdout}");
        assert!(stdout.contains("ARGS=--version\n"), "unexpected stdout: {stdout}");

        // 2. CUDA_HOME pointing directly at a directory containing libcudart.so.12 works.
        let out2 = Command::new(&wrapper)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("CUDA_HOME", &direct_lib)
            .env("INKWELL_PREFILL_CHUNK", "512")
            .output()
            .expect("run wrapper with direct CUDA_HOME");
        assert!(
            out2.status.success(),
            "wrapper failed: {}",
            String::from_utf8_lossy(&out2.stderr)
        );
        let stdout2 = String::from_utf8_lossy(&out2.stdout);
        let expected_ld2 = format!(
            "LD={}:{}",
            current.join("lib").display(),
            direct_lib.display()
        );
        assert!(stdout2.contains(&expected_ld2), "unexpected stdout: {stdout2}");
        assert!(stdout2.contains("CHUNK=512\n"), "unexpected stdout: {stdout2}");

        // 3. Unset INKWELL_CUDA_HOME / CUDA_HOME / HOME never picks /lib64.
        let out3 = Command::new(&wrapper)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .output()
            .expect("run wrapper with empty env");
        assert!(
            out3.status.success(),
            "wrapper failed with empty env: {}",
            String::from_utf8_lossy(&out3.stderr)
        );
        let stdout3 = String::from_utf8_lossy(&out3.stdout);
        assert!(
            !stdout3.contains(":/lib64"),
            "wrapper must never fall back to /lib64: {stdout3}"
        );
    }

    #[test]
    fn wrapper_script_never_probes_empty_prefix_lib64() {
        let script = wrapper_script(&PathBuf::from("/opt/inkwell"));
        assert!(!script.contains("\"${INKWELL_CUDA_HOME:-}/lib64\""));
        assert!(!script.contains("\"${CUDA_HOME:-}/lib64\""));
        assert!(script.contains("/usr/local/cuda-12*/lib64"));
    }

    #[cfg(unix)]
    #[test]
    fn refresh_wrapper_delegates_to_installed_binary_and_falls_back() {
        use std::os::unix::fs::PermissionsExt;

        let base = TempDir::new("refresh");
        let root = base.join("data");
        let current = root.join("current");
        let wrapper = base.join("bin").join("inkwell");
        fs::create_dir_all(&current).expect("create current dir");

        // 1. Installed binary supports `--refresh-wrapper` -> its output wins.
        let bin = current.join("inkwell");
        fs::write(
            &bin,
            format!(
                "#!/usr/bin/env sh\nmkdir -p {}\nprintf '# new-binary-wrapper %s\\n' \"$*\" > {}\n",
                sh_quote(&wrapper.parent().expect("parent").to_string_lossy()),
                sh_quote(&wrapper.to_string_lossy()),
            ),
        )
        .expect("write delegating stub");
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("chmod stub");

        refresh_wrapper_to(&root, &wrapper).expect("delegate refresh");
        let content = fs::read_to_string(&wrapper).expect("read delegated wrapper");
        assert_eq!(content, "# new-binary-wrapper update --refresh-wrapper\n");

        // 2. Installed binary rejects `--refresh-wrapper` (old release) -> falls back to local template.
        fs::write(&bin, "#!/usr/bin/env sh\nexit 2\n").expect("write failing stub");
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("chmod failing stub");

        refresh_wrapper_to(&root, &wrapper).expect("fallback refresh");
        let fallback = fs::read_to_string(&wrapper).expect("read fallback wrapper");
        assert!(
            fallback.contains("try_cuda_dir"),
            "expected fallback wrapper template, got: {fallback}"
        );
    }

    #[test]
    fn hidden_temp_version_dirs_are_ignored_by_scan_rollback_and_prune() {
        // `fetch_and_activate` extracts into `.versions/.{tag}.tmp-<pid>` and
        // parks the replaced install in `.{tag}.old-<pid>`. Both are newer than
        // every real install, so treating them as versions let `--rollback`
        // point `current` at a half-extracted directory and let prune delete
        // the real rollback target instead of the temp dir.
        let base = TempDir::new("dot-versions");
        let versions = base.join("versions");
        fake_install(&versions, "v0.1.2");
        fake_install(&versions, "v0.1.3");
        fake_install(&versions, ".v0.1.3.tmp-1234");
        fake_install(&versions, ".v0.1.2.old-5678");

        let mut names: Vec<String> = version_dirs(&versions)
            .expect("read versions dir")
            .into_iter()
            .map(|(_, name)| name)
            .collect();
        names.sort();
        assert_eq!(
            names,
            ["v0.1.2", "v0.1.3"],
            "version_dirs must see only real installs"
        );

        // Rollback (as `rollback()` builds the list) skips temp dirs.
        let installed: Vec<_> = version_dirs(&versions)
            .expect("read versions dir")
            .into_iter()
            .filter(|(_, name)| versions.join(name).join("inkwell").is_file())
            .collect();
        assert_eq!(
            pick_rollback_target(&installed, Some("v0.1.3")),
            Some("v0.1.2".to_owned()),
            "rollback must land on the real previous version, not .old-5678"
        );

        // A hand-built list is filtered defensively too.
        let at = |secs: u64| UNIX_EPOCH + Duration::from_secs(secs);
        let hand_built = vec![
            (at(9), ".v0.1.3.tmp-1234".to_owned()),
            (at(8), ".v0.1.2.old-5678".to_owned()),
            (at(2), "v0.1.2".to_owned()),
        ];
        assert_eq!(
            pick_rollback_target(&hand_built, None),
            Some("v0.1.2".to_owned())
        );

        // Prune: temp dirs must neither be deleted nor take the single
        // "previous version" slot that keeps the rollback target alive.
        let listed = vec![
            (at(9), ".v0.1.3.tmp-1234".to_owned()),
            (at(8), ".v0.1.2.old-5678".to_owned()),
            (at(7), "v0.1.3".to_owned()),
            (at(6), "v0.1.2".to_owned()),
            (at(1), "v0.1.1".to_owned()),
        ];
        assert_eq!(
            versions_to_prune(&listed, "v0.1.3"),
            ["v0.1.1"],
            "v0.1.2 (the rollback target) must survive"
        );
    }

    #[test]
    fn check_needs_no_data_root() {
        // `--check` only reads the latest remote tag, so it must keep working
        // when HOME is unset (`env -i inkwell update --check`).
        assert!(!needs_data_root(&UpdateAction::Check));
        for action in [
            UpdateAction::Install,
            UpdateAction::Rollback,
            UpdateAction::RefreshWrapper,
            UpdateAction::InstallTag("v0.1.2".to_owned()),
        ] {
            assert!(
                needs_data_root(&action),
                "{action:?} writes under the data root"
            );
        }
    }
}
