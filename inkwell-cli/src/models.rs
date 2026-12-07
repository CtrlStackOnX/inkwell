//! Local EXL3 model discovery and curated Hugging Face EXL3 preset downloader.

use crate::cli_ui::ansi::{color, BOLD, CYAN, DIM, GREEN, RESET, YELLOW};
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Picker result when the user quits.
///
/// Callers treat it as a clean exit rather than an error, so both the producer
/// and the consumers compare against this constant instead of a bare string.
pub const CANCELLED: &str = "cancelled";

/// A curated Hugging Face EXL3 model preset.
#[derive(Debug, Clone, Copy)]
struct HfPreset {
    /// Short local directory slug under `~/models/`.
    slug: &'static str,
    /// Hugging Face repository ID (`owner/repo`).
    repo_id: &'static str,
    /// Human-readable quantization / footprint note.
    detail: &'static str,
    /// Approximate download size.
    size_label: &'static str,
    /// SHA-256 of `model.safetensors.index.json` (used for fast local deduplication).
    index_sha256: &'static str,
}

/// Curated EXL3-only presets for v0.1.
const EXL3_PRESETS: &[HfPreset] = &[
    HfPreset {
        slug: "inkling-2-mini-exl3-2.26bpw",
        repo_id: "vcruz305/Inkling-2-Mini-SAGE-REXL3-2.26bpw",
        detail: "EXL3 2.26 bpw · recommended for 6 GB VRAM",
        size_label: "~8.3 GB",
        index_sha256: "2d6289f043f8ba8e99cfcffad03ce3c866f812a2a683ba6cf13e7f31cf5984cc",
    },
    HfPreset {
        slug: "inkling-2-mini-exl3-2.92bpw",
        repo_id: "vcruz305/Inkling-2-Mini-SAGE-REXL3-2.92bpw",
        detail: "EXL3 2.92 bpw · 8–12 GB VRAM",
        size_label: "~10.5 GB",
        index_sha256: "e08f8a1bd22ec73339f434fcf863f730f1345c50da14542ba1de5b9f5f4334a6",
    },
    HfPreset {
        slug: "inkling-2-mini-exl3-4.23bpw",
        repo_id: "vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw",
        detail: "EXL3 4.23 bpw · 16+ GB VRAM",
        size_label: "~14.5 GB",
        index_sha256: "ff7459c15c3bcfc80fc72a0f167693532cf7ba3e1084f5e9320d61e763806567",
    },
];

/// A discovered local EXL3 model directory.
#[derive(Debug, Clone)]
struct LocalModel {
    /// Directory name.
    name: String,
    /// Absolute path.
    path: PathBuf,
    /// Total bytes of non-symlink `.safetensors` shards in this directory.
    size_bytes: u64,
    /// SHA-256 of `model.safetensors.index.json`.
    index_sha256: String,
    /// Matched curated preset (when SHA-256 matches).
    matched_preset: Option<&'static HfPreset>,
}

/// Root directory where local models live (`$INKWELL_MODELS_DIR` or `~/models`).
#[must_use]
fn models_dir() -> PathBuf {
    if let Ok(d) = std::env::var("INKWELL_MODELS_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    PathBuf::from(home).join("models")
}

fn is_exl3_dir(dir: &Path) -> bool {
    dir.is_dir() && dir.join("model.safetensors.index.json").is_file()
}

/// Directory names that belong to an in-flight download (`<slug>.partial.<pid>`)
/// or a replacement (`<slug>.old.<pid>`). They hold a complete-looking index, so
/// discovery has to skip them by name or they show up as installed models.
fn is_transient_name(name: &str) -> bool {
    name.contains(".partial.") || name.contains(".old.")
}

fn safetensors_size(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else { return 0 };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            if let Ok(meta) = fs::symlink_metadata(&p) {
                if !meta.file_type().is_symlink() {
                    total += meta.len();
                }
            }
        }
    }
    total
}

/// Incremental SHA-256 (FIPS 180-4), so downloads are verified with no
/// external `sha256sum` binary and no whole-file buffer in RAM.
struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    filled: usize,
    bit_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
                0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
            ],
            block: [0u8; 64],
            filled: 0,
            bit_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.bit_len = self
            .bit_len
            .wrapping_add((data.len() as u64).wrapping_mul(8));
        while !data.is_empty() {
            let take = (64 - self.filled).min(data.len());
            self.block[self.filled..self.filled + take].copy_from_slice(&data[..take]);
            self.filled += take;
            data = &data[take..];
            if self.filled == 64 {
                let block = self.block;
                self.compress(&block);
                self.filled = 0;
            }
        }
    }

    #[expect(
        clippy::needless_range_loop,
        clippy::many_single_char_names,
        reason = "the SHA-256 message schedule and round state index directly"
    )]
    fn compress(&mut self, chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let b = i * 4;
            w[i] = u32::from_be_bytes([chunk[b], chunk[b + 1], chunk[b + 2], chunk[b + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bit_len = self.bit_len;
        self.block[self.filled] = 0x80;
        self.filled += 1;
        if self.filled > 56 {
            self.block[self.filled..].fill(0);
            let block = self.block;
            self.compress(&block);
            self.filled = 0;
        }
        self.block[self.filled..56].fill(0);
        self.block[56..].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.block;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// Lowercase hex digest of everything fed so far.
    fn hex(self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.finish() {
            use std::fmt::Write as _;
            let _ = write!(out, "{byte:02x}");
        }
        out
    }
}

/// SHA-256 of `data` as lowercase hex.
#[must_use]
fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.hex()
}

/// SHA-256 of a file as lowercase hex, streamed in 64 KiB blocks so a multi-GB
/// archive is never held in memory.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path)
        .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if n == 0 {
            return Ok(hasher.hex());
        }
        hasher.update(&buf[..n]);
    }
}

fn index_sha256(dir: &Path) -> String {
    // The index JSON is a few KiB, so a whole-file read beats streaming here.
    match fs::read(dir.join("model.safetensors.index.json")) {
        Ok(bytes) => sha256_hex(&bytes),
        Err(_) => String::new(),
    }
}

/// Scan `models_dir()` for downloaded EXL3 model directories.
#[must_use]
fn discover_local_exl3() -> Vec<LocalModel> {
    let root = models_dir();
    let Ok(rd) = fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if is_usable_exl3(&p) {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_owned();
            if is_transient_name(&name) {
                continue;
            }
            let sha = index_sha256(&p);
            let matched_preset = EXL3_PRESETS.iter().find(|pr| pr.index_sha256 == sha);
            found.push(LocalModel {
                name,
                size_bytes: safetensors_size(&p),
                path: p,
                index_sha256: sha,
                matched_preset,
            });
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

fn missing_presets(local: &[LocalModel]) -> Vec<&'static HfPreset> {
    EXL3_PRESETS
        .iter()
        .filter(|p| !local.iter().any(|m| m.index_sha256 == p.index_sha256))
        .collect()
}

fn format_gib(bytes: u64) -> String {
    #[expect(
        clippy::cast_precision_loss,
        reason = "GiB display only needs f64's mantissa"
    )]
    let gib = bytes as f64 / 1_073_741_824.0;
    format!("{gib:.1} GiB")
}

/// Soft vision-tower flag shown in the catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisionTower {
    /// `INKWELL_VISION=1`
    On,
    /// Text-only inference (the v0.1 default).
    Off,
}

impl VisionTower {
    fn from_env() -> Self {
        Self::from_value(std::env::var("INKWELL_VISION").ok().as_deref())
    }

    /// `INKWELL_VISION` uses the same truthy spellings as `--dev` / `INKWELL_DEV`
    /// (`1`/`true`/`yes`/`on`, case-insensitive, surrounding space ignored);
    /// everything else - including a typo - leaves the v0.1 default of Off.
    fn from_value(raw: Option<&str>) -> Self {
        if raw.and_then(crate::truthy_flag) == Some(true) {
            Self::On
        } else {
            Self::Off
        }
    }

    fn label(self) -> String {
        let tty = io::stdout().is_terminal();
        match self {
            Self::On => format!("{}[vision: ON]{}", color(tty, GREEN), color(tty, RESET)),
            Self::Off => format!("{}[vision: OFF]{}", color(tty, DIM), color(tty, RESET)),
        }
    }

    /// Flip the soft flag (`v` in the picker).
    const fn toggled(self) -> Self {
        match self {
            Self::On => Self::Off,
            Self::Off => Self::On,
        }
    }
}

fn render_catalog(local: &[LocalModel], available: &[&HfPreset], vision: VisionTower) {
    let tty = io::stdout().is_terminal();
    let root = models_dir();
    let v_tag = vision.label();

    println!(
        "\n{}{}inkwell models{}  {}({}){}",
        color(tty, BOLD),
        color(tty, CYAN),
        color(tty, RESET),
        color(tty, DIM),
        root.display(),
        color(tty, RESET)
    );

    println!("\n{}Downloaded (EXL3):{}", color(tty, BOLD), color(tty, RESET));
    if local.is_empty() {
        println!(
            "  {}(none found in {}){}",
            color(tty, DIM),
            root.display(),
            color(tty, RESET)
        );
    } else {
        for (i, m) in local.iter().enumerate() {
            let tag = m
                .matched_preset
                .map_or("EXL3", |p| p.detail.split(" · ").next().unwrap_or("EXL3"));
            println!(
                "  {}[{}]{} {:<30} {}{} · {} · {}{}  {v_tag}",
                color(tty, GREEN),
                i + 1,
                color(tty, RESET),
                m.name,
                color(tty, DIM),
                tag,
                format_gib(m.size_bytes),
                m.path.display(),
                color(tty, RESET)
            );
        }
    }

    if !available.is_empty() {
        println!(
            "\n{}Available to download (Hugging Face · EXL3):{}",
            color(tty, BOLD),
            color(tty, RESET)
        );
        for (j, p) in available.iter().enumerate() {
            println!(
                "  {}[{}]{} {:<44} {}{} · {}{}  {v_tag}",
                color(tty, CYAN),
                local.len() + j + 1,
                color(tty, RESET),
                p.repo_id,
                color(tty, DIM),
                p.detail,
                p.size_label,
                color(tty, RESET)
            );
        }
    }
    println!();
}

/// Print all local EXL3 models and not-yet-downloaded Hugging Face EXL3 presets.
pub fn print_model_catalog() {
    let local = discover_local_exl3();
    let available = missing_presets(&local);
    render_catalog(&local, &available, VisionTower::from_env());
}

/// Hugging Face download CLIs, newest spelling first.
const HF_CLIS: [&str; 2] = ["hf", "huggingface-cli"];

/// Scratch directory a download fills before it is verified and renamed.
///
/// The pid keeps two concurrent `inkwell models` pickers apart, and the
/// `.partial` suffix keeps a half-filled snapshot out of `discover_local_exl3`.
fn staging_dir(slug: &str) -> PathBuf {
    models_dir().join(format!("{slug}.partial.{}", std::process::id()))
}

/// Move a verified staging directory to `dest`.
///
/// Any previous install is renamed aside first and only deleted once the new
/// one is in place, so a failed re-download never destroys a working model.
fn install_staged(staging: &Path, dest: &Path) -> Result<PathBuf, String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let name = dest
        .file_name()
        .map_or_else(|| "model".to_owned(), |n| n.to_string_lossy().into_owned());
    let backup = dest.with_file_name(format!("{name}.old.{}", std::process::id()));
    let _ = fs::remove_dir_all(&backup);
    if dest.exists() {
        fs::rename(dest, &backup)
            .map_err(|e| format!("failed to move aside {}: {e}", dest.display()))?;
    }
    match fs::rename(staging, dest) {
        Ok(()) => {
            let _ = fs::remove_dir_all(&backup);
            Ok(dest.to_path_buf())
        }
        Err(e) => {
            // Put the previous install back before reporting the failure.
            if backup.exists() {
                let _ = fs::rename(&backup, dest);
            }
            let _ = fs::remove_dir_all(staging);
            Err(format!("failed to install {}: {e}", dest.display()))
        }
    }
}

/// Download a curated Hugging Face EXL3 preset into `~/models/<slug>`.
///
/// Tries `hf`, then the older `huggingface-cli`. The download lands in a
/// temporary staging directory and is renamed into place only after the
/// snapshot really is the preset the catalog advertises; on failure only the
/// staging directory is removed, so an earlier working install survives.
fn download_preset(preset: &HfPreset) -> Result<PathBuf, String> {
    let dest = models_dir().join(preset.slug);
    let staging = staging_dir(preset.slug);
    // Leftovers from a killed run are never a working install: clear them.
    let _ = fs::remove_dir_all(&staging);
    fs::create_dir_all(&staging).map_err(|e| format!("failed to create {}: {e}", staging.display()))?;

    eprintln!(
        "inkwell: downloading {} ({}) -> {} ...",
        preset.repo_id,
        preset.size_label,
        dest.display()
    );

    let mut last_error: Option<String> = None;
    for cli in HF_CLIS {
        let status = match Command::new(cli)
            .args([
                "download",
                preset.repo_id,
                "--local-dir",
                &staging.to_string_lossy(),
            ])
            .status()
        {
            Ok(status) => status,
            // This spelling is not installed: fall through to the next one.
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                last_error = Some(format!("failed to run {cli}: {e}"));
                break;
            }
        };
        if !status.success() {
            last_error = Some(format!(
                "{cli} download failed for {} ({status}); check network or `{cli} auth login`",
                preset.repo_id
            ));
            break;
        }
        return match verify_download(preset, &staging) {
            Ok(()) => install_staged(&staging, &dest),
            Err(e) => {
                let _ = fs::remove_dir_all(&staging);
                Err(e)
            }
        };
    }

    // Never leave a half-populated directory that later scans as a valid model.
    let _ = fs::remove_dir_all(&staging);
    Err(last_error.unwrap_or_else(|| {
        format!(
            "neither `hf` nor `huggingface-cli` was found in PATH.\nInstall with: pip install -U huggingface_hub\nThen run: hf download {} --local-dir {}",
            preset.repo_id,
            dest.display()
        )
    }))
}

/// Shard files named by the index `weight_map`, sorted and deduplicated.
fn shard_names(index: &serde_json::Value, index_path: &Path) -> Result<Vec<String>, String> {
    let weight_map = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| format!("{} has no weight_map object", index_path.display()))?;
    let mut shards: Vec<String> = weight_map
        .values()
        .filter_map(serde_json::Value::as_str)
        .map(ToOwned::to_owned)
        .collect();
    shards.sort_unstable();
    shards.dedup();
    Ok(shards)
}

/// Everything wrong with the downloaded weights; empty when they look complete.
///
/// Verifying only `model.safetensors.index.json` accepts a snapshot whose JSON
/// downloaded but whose 8-10 GB of weights did not, which later fails deep
/// inside the loader with a confusing error. So every shard the index names must
/// exist and be non-empty, and when the index records `metadata.total_size` the
/// shards on disk must add up to at least that much: each safetensors shard
/// carries a small JSON header, so a complete set is always larger than the
/// payload, while a truncated download is smaller.
fn bad_shards(dir: &Path) -> Result<Vec<String>, String> {
    let index_path = dir.join("model.safetensors.index.json");
    let raw = fs::read_to_string(&index_path)
        .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
    let index: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid {}: {e}", index_path.display()))?;
    let shards = shard_names(&index, &index_path)?;
    if shards.is_empty() {
        // An index with no weight entries describes a model with no weights:
        // loading it can only fail, so it is not an installed model.
        return Ok(vec![format!(
            "{} lists no weight shards",
            index_path.display()
        )]);
    }

    let mut problems = Vec::new();
    let mut on_disk = 0u64;
    for shard in &shards {
        match fs::metadata(dir.join(shard)) {
            Ok(meta) if meta.len() > 0 => on_disk += meta.len(),
            _ => problems.push(format!("{shard} is missing or empty")),
        }
    }
    if !problems.is_empty() {
        // A missing shard already explains a short total: one problem is enough.
        return Ok(problems);
    }

    if let Some(total) = index
        .get("metadata")
        .and_then(|m| m.get("total_size"))
        .and_then(serde_json::Value::as_u64)
    {
        if on_disk < total {
            problems.push(format!(
                "shards hold {on_disk} bytes but the index declares metadata.total_size = {total} (truncated download)"
            ));
        }
    }
    Ok(problems)
}

/// Whether `dir` is an installed model the CLI can actually load.
///
/// The index alone is not enough: a half-deleted or interrupted install keeps
/// `model.safetensors.index.json` while losing weight shards, and offering such
/// a directory makes `inkwell serve` fail deep inside the loader. So the shards
/// the index names must all be present, non-empty, and add up to at least the
/// declared `metadata.total_size`. An unreadable or invalid index counts as
/// unusable rather than as an error: discovery must keep scanning.
fn is_usable_exl3(dir: &Path) -> bool {
    is_exl3_dir(dir) && bad_shards(dir).is_ok_and(|problems| problems.is_empty())
}

/// Check a downloaded snapshot against the preset's catalog hash, then check
/// that every weight shard the index references really arrived.
///
/// Never deletes anything: the caller owns the staging directory's lifetime.
fn verify_download(preset: &HfPreset, dir: &Path) -> Result<(), String> {
    let got = index_sha256(dir);
    if got != preset.index_sha256 {
        let actual = if got.is_empty() {
            "missing model.safetensors.index.json".to_owned()
        } else {
            got
        };
        return Err(format!(
            "downloaded {} does not match preset {}: expected index SHA-256 {}, got {actual}",
            preset.repo_id, preset.slug, preset.index_sha256
        ));
    }

    let bad = bad_shards(dir)?;
    if let Some(first) = bad.first() {
        let rest = bad.len() - 1;
        return Err(format!(
            "downloaded {} is incomplete: {first}{}",
            preset.slug,
            if rest == 0 {
                String::new()
            } else {
                format!(" (and {rest} more weight-shard problem(s))")
            }
        ));
    }
    Ok(())
}

/// Selection returned by the interactive model picker.
#[derive(Debug, Clone)]
pub struct ModelChoice {
    /// Local path to the selected (or freshly downloaded) EXL3 model directory.
    pub path: String,
    /// Soft vision-tower toggle state (`false` by default in v0.1).
    pub vision_enabled: bool,
}

/// Interactive selector used when `inkwell serve` or `inkwell chat` is invoked without `<model>`.
pub fn select_or_download_model() -> Result<ModelChoice, String> {
    let tty = io::stdout().is_terminal();
    let local = discover_local_exl3();
    let available = missing_presets(&local);
    let mut vision = VisionTower::from_env();

    // Non-interactive callers (scripts, pipes, CI) must not get the catalog
    // menu on stdout: take the first local model silently, or fail with a hint.
    if !io::stdin().is_terminal() {
        if let Some(first) = local.first() {
            // Say which model was picked: a script reading stdout must stay
            // machine-readable, but silently choosing a 10 GB model is worse.
            eprintln!("inkwell: using {}", first.path.display());
            return Ok(ModelChoice {
                path: first.path.to_string_lossy().into_owned(),
                vision_enabled: vision == VisionTower::On,
            });
        }
        return Err(format!(
            "no local EXL3 models in {} and stdin is not a terminal, so the download picker cannot run; pass <model>, set INKWELL_MODELS_DIR, or run 'inkwell models' in a terminal to download a preset",
            models_dir().display()
        ));
    }

    // `EXL3_PRESETS` is a non-empty const, so `available` can never be empty and
    // `total` is always at least one: there is no empty catalog to reject.
    let total = local.len() + available.len();

    // With nothing installed there is no default: defaulting to entry 1 would
    // silently start an 8-10 GB download on a bare Enter.
    let default_idx = if local.is_empty() { None } else { Some(1usize) };
    loop {
        render_catalog(&local, &available, vision);
        let hint = match default_idx {
            Some(idx) => format!("default {idx}, v=toggle vision, q=quit"),
            None => "v=toggle vision, q=quit".to_owned(),
        };
        print!(
            "{}Select model [1-{total}] ({hint}):{} ",
            color(tty, BOLD),
            color(tty, RESET)
        );
        let _ = io::stdout().flush();
        let mut line = String::new();
        let n = io::stdin()
            .read_line(&mut line)
            .map_err(|e| format!("failed to read selection: {e}"))?;
        if n == 0 {
            return Err(CANCELLED.to_owned());
        }
        let s = line.trim();
        if s.eq_ignore_ascii_case("q") || s.eq_ignore_ascii_case("quit") {
            return Err(CANCELLED.to_owned());
        }
        if s.eq_ignore_ascii_case("v") || s.eq_ignore_ascii_case("vision") {
            vision = vision.toggled();
            continue;
        }
        let choice: usize = if s.is_empty() {
            if let Some(idx) = default_idx {
                idx
            } else {
                println!(
                    "{}Nothing is downloaded by default: type 1-{total} to pick a preset, 'v', or 'q'.{}",
                    color(tty, YELLOW),
                    color(tty, RESET)
                );
                continue;
            }
        } else {
            match s.parse() {
                Ok(v) if (1..=total).contains(&v) => v,
                _ => {
                    println!(
                        "{}Please enter 1-{total}, 'v' to toggle vision tower, or 'q' to quit.{}",
                        color(tty, YELLOW),
                        color(tty, RESET)
                    );
                    continue;
                }
            }
        };

        let path = if choice <= local.len() {
            local[choice - 1].path.to_string_lossy().into_owned()
        } else {
            let preset = available[choice - local.len() - 1];
            download_preset(preset)?.to_string_lossy().into_owned()
        };

        return Ok(ModelChoice {
            path,
            vision_enabled: vision == VisionTower::On,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{sha256_file, sha256_hex};
    use crate::test_support::TempDir;

    /// NIST FIPS 180-4 example vectors plus the padding boundaries that a
    /// hand-rolled SHA-256 gets wrong.
    #[test]
    fn sha256_hex_matches_the_nist_known_answers() {
        let cases: [(&[u8], &str); 6] = [
            (
                b"",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            // 55 bytes: the last length that fits before an extra padding block.
            (
                b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
            ),
            // 56 bytes: first length that needs a second padding block.
            (
                b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
            ),
            // 64 bytes: exactly one full block plus padding.
            (
                b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
            ),
        ];
        for (input, want) in cases {
            assert_eq!(sha256_hex(input), want, "len {}", input.len());
        }
    }

    #[test]
    fn sha256_file_hashes_through_the_streaming_path() {
        let dir = TempDir::new("sha");
        let path = dir.join("payload.bin");
        // 40 bytes -> one 4-byte block then the 64 KiB read buffer tail.
        std::fs::write(&path, b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
            .expect("write payload");
        assert_eq!(
            sha256_file(&path).expect("hash file"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert!(sha256_file(&dir.join("missing.bin")).is_err());
    }

    #[test]
    fn transient_download_directories_are_not_models() {
        assert!(super::is_transient_name(
            "inkling-2-mini-exl3-2.26bpw.partial.4242"
        ));
        assert!(super::is_transient_name(
            "inkling-2-mini-exl3-2.26bpw.old.4242"
        ));
        assert!(!super::is_transient_name("inkling-2-mini-exl3-2.26bpw"));
        assert!(!super::is_transient_name("partial-notes"));
        assert!(!super::is_transient_name("old"));
    }

    #[test]
    fn sizes_are_labelled_in_binary_units() {
        // 1 GiB divides by 2^30; the label must not claim decimal GB.
        assert_eq!(super::format_gib(1_073_741_824), "1.0 GiB");
        assert_eq!(super::format_gib(0), "0.0 GiB");
        assert_eq!(super::format_gib(8_912_896_000), "8.3 GiB");
    }

    /// Minimal preset whose index hash is the hash of `index` itself.
    fn preset_for_index(index: &[u8]) -> super::HfPreset {
        super::HfPreset {
            slug: "test-preset",
            repo_id: "test/preset",
            detail: "test",
            size_label: "~0 GiB",
            // The struct stores `&'static str`; a test process is short-lived,
            // so leaking these few bytes is the cheapest way to satisfy it.
            index_sha256: Box::leak(sha256_hex(index).into_boxed_str()),
        }
    }

    /// Build a directory holding `index` plus the files in `shards`.
    fn snapshot_dir(tag: &str, index: &[u8], shards: &[(&str, &[u8])]) -> TempDir {
        let dir = TempDir::new(tag);
        std::fs::write(dir.join("model.safetensors.index.json"), index).expect("write index");
        for (name, body) in shards {
            std::fs::write(dir.join(name), body).expect("write shard");
        }
        dir
    }

    #[test]
    fn verify_download_detects_missing_weight_shards() {
        let index = br#"{"metadata":{},"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors","c":"model-00001-of-00002.safetensors"}}"#;
        let preset = preset_for_index(index);

        // Index hash matches, but neither shard arrived: the snapshot is incomplete.
        let dir = snapshot_dir("missing", index, &[]);
        let err = super::verify_download(&preset, &dir).expect_err("missing shards must fail");
        assert!(err.contains("incomplete"), "unexpected: {err}");
        assert!(err.contains("model-00001-of-00002.safetensors"), "unexpected: {err}");

        // One shard present, one empty (a truncated download).
        let dir = snapshot_dir(
            "empty",
            index,
            &[
                ("model-00001-of-00002.safetensors", b"weights"),
                ("model-00002-of-00002.safetensors", b""),
            ],
        );
        let err = super::verify_download(&preset, &dir).expect_err("empty shard must fail");
        assert!(
            err.contains("model-00002-of-00002.safetensors"),
            "unexpected: {err}"
        );

        // Both shards present and non-empty: the snapshot is accepted.
        let dir = snapshot_dir(
            "complete",
            index,
            &[
                ("model-00001-of-00002.safetensors", b"weights"),
                ("model-00002-of-00002.safetensors", b"more weights"),
            ],
        );
        super::verify_download(&preset, &dir).expect("complete snapshot must verify");
    }

    #[test]
    fn verify_download_rejects_an_index_hash_mismatch() {
        let index = br#"{"weight_map":{"a":"model.safetensors"}}"#;
        let preset = preset_for_index(b"a different index");
        let dir = snapshot_dir("mismatch", index, &[("model.safetensors", b"w")]);
        let err = super::verify_download(&preset, &dir).expect_err("hash mismatch must fail");
        assert!(err.contains("does not match preset"), "unexpected: {err}");
        assert!(
            dir.join("model.safetensors.index.json").is_file(),
            "verification must not delete the snapshot it rejected"
        );
    }

    #[test]
    fn bad_shards_reports_a_missing_weight_map() {
        let index = br#"{"metadata":{}}"#;
        let dir = snapshot_dir("noweightmap", index, &[]);
        let err = super::bad_shards(&dir).expect_err("no weight_map must be an error");
        assert!(err.contains("no weight_map"), "unexpected: {err}");
    }

    #[test]
    fn bad_shards_detects_truncated_shards_against_metadata_total_size() {
        // The index promises 100 bytes of weights; each shard adds a JSON header,
        // so a complete set is larger than that and a truncated one is smaller.
        let index = br#"{"metadata":{"total_size":100},"weight_map":{"a":"model-00001-of-00001.safetensors"}}"#;
        let preset = preset_for_index(index);

        let short = snapshot_dir(
            "truncated",
            index,
            &[("model-00001-of-00001.safetensors", b"short")],
        );
        let problems = super::bad_shards(&short).expect("the index parses");
        assert_eq!(problems.len(), 1, "got: {problems:?}");
        assert!(
            problems[0].contains("truncated download"),
            "got: {}",
            problems[0]
        );
        assert!(
            problems[0].contains("metadata.total_size = 100"),
            "got: {}",
            problems[0]
        );
        let err = super::verify_download(&preset, &short).expect_err("truncated shards must fail");
        assert!(err.contains("incomplete"), "got: {err}");
        assert!(err.contains("truncated download"), "got: {err}");

        // Exactly total_size bytes on disk is accepted (a complete shard is
        // always a little larger, so `>=` is the right comparison).
        let payload = vec![0u8; 100];
        let complete = snapshot_dir(
            "complete-size",
            index,
            &[("model-00001-of-00001.safetensors", payload.as_slice())],
        );
        assert!(
            super::bad_shards(&complete)
                .expect("the index parses")
                .is_empty(),
            "a complete shard set must pass"
        );
        super::verify_download(&preset, &complete).expect("complete snapshot must verify");

        // Without metadata.total_size the size check is skipped, not assumed.
        let no_total = br#"{"weight_map":{"a":"model-00001-of-00001.safetensors"}}"#;
        let dir = snapshot_dir("no-total", no_total, &[("model-00001-of-00001.safetensors", b"x")]);
        assert_eq!(
            super::bad_shards(&dir).expect("the index parses"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn unusable_installs_are_not_offered_as_models() {
        let index = br#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#;
        let shard1 = "model-00001-of-00002.safetensors";
        let shard2 = "model-00002-of-00002.safetensors";
        let dir = snapshot_dir(
            "usable",
            index,
            &[(shard1, b"weights"), (shard2, b"more weights")],
        );
        assert!(
            super::is_usable_exl3(&dir),
            "index plus every named shard is a usable model"
        );
        let _ = std::fs::remove_dir_all(&dir);

        // A half-deleted install keeps the index and loses a shard: the old
        // index-only check offered it, and loading it failed later.
        let dir = snapshot_dir("half-deleted", index, &[(shard1, b"weights")]);
        assert!(
            super::is_exl3_dir(&dir),
            "the index is still there, so this is the case being guarded"
        );
        assert!(
            !super::is_usable_exl3(&dir),
            "a missing shard must not be offered as a model"
        );
        let _ = std::fs::remove_dir_all(&dir);

        // A truncated shard (zero bytes) is just as unusable.
        let dir = snapshot_dir("empty-shard", index, &[(shard1, b"weights"), (shard2, b"")]);
        assert!(
            !super::is_usable_exl3(&dir),
            "an empty shard must not be offered as a model"
        );
        let _ = std::fs::remove_dir_all(&dir);

        // An index with no weight entries describes no weights at all.
        let dir = snapshot_dir("no-shards", br#"{"weight_map":{}}"#, &[]);
        assert!(
            !super::is_usable_exl3(&dir),
            "an index that names no shard must not be offered as a model"
        );
        let _ = std::fs::remove_dir_all(&dir);

        // An unreadable index is a discovery miss, not a crash.
        let dir = snapshot_dir("bad-index", b"{not json", &[(shard1, b"weights")]);
        assert!(
            !super::is_usable_exl3(&dir),
            "an invalid index must not be offered as a model"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_exl3_dir_requires_the_safetensors_index() {
        let dir = TempDir::new("exl3");
        assert!(!super::is_exl3_dir(&dir), "an empty directory is not a model");
        std::fs::write(dir.join("model.safetensors"), b"weights").expect("write shard");
        assert!(
            !super::is_exl3_dir(&dir),
            "a shard without the index is not a model"
        );
        std::fs::write(dir.join("model.safetensors.index.json"), b"{}").expect("write index");
        assert!(super::is_exl3_dir(&dir), "index + shard is a model");
        assert!(
            !super::is_exl3_dir(&dir.join("model.safetensors.index.json")),
            "a plain file is not a model directory"
        );
    }

    #[test]
    fn safetensors_size_sums_only_real_shard_files() {
        let dir = TempDir::new("size");
        std::fs::write(dir.join("model-00001.safetensors"), vec![0u8; 10]).expect("write shard");
        std::fs::write(dir.join("model-00002.safetensors"), vec![0u8; 32]).expect("write shard");
        std::fs::write(dir.join("model.safetensors.index.json"), b"{}").expect("write index");
        std::fs::write(dir.join("notes.bin"), vec![0u8; 7]).expect("write unrelated file");
        assert_eq!(super::safetensors_size(&dir), 42);

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                dir.join("model-00001.safetensors"),
                dir.join("linked.safetensors"),
            )
            .expect("create symlink");
            assert_eq!(
                super::safetensors_size(&dir),
                42,
                "a symlinked shard must not be counted twice"
            );
        }

        assert_eq!(
            super::safetensors_size(&dir.join("missing")),
            0,
            "a missing directory is empty, not an error"
        );
    }

    #[test]
    fn vision_flag_accepts_the_same_truthy_spellings_as_dev() {
        use super::VisionTower;
        for on in ["1", "true", "TRUE", "Yes", "on", " ON "] {
            assert_eq!(
                VisionTower::from_value(Some(on)),
                VisionTower::On,
                "{on:?} must enable vision"
            );
        }
        for off in ["0", "false", "No", "off", "", "  ", "garbage"] {
            assert_eq!(
                VisionTower::from_value(Some(off)),
                VisionTower::Off,
                "{off:?} must leave vision off"
            );
        }
        assert_eq!(VisionTower::from_value(None), VisionTower::Off);
    }

    #[test]
    fn install_staged_replaces_the_previous_snapshot() {
        let dir = TempDir::new("install");
        let dest = dir.join("model");
        let staging = dir.join("model.partial.1");
        std::fs::create_dir_all(dest.join("nested")).expect("create previous install");
        std::fs::write(dest.join("old.txt"), b"old").expect("write old file");
        std::fs::create_dir_all(&staging).expect("create staging dir");
        std::fs::write(staging.join("new.txt"), b"new").expect("write new file");

        let installed = super::install_staged(&staging, &dest).expect("install staged snapshot");
        assert_eq!(installed, dest);
        assert!(dest.join("new.txt").is_file(), "the new snapshot must be in place");
        assert!(
            !dest.join("old.txt").exists(),
            "the previous install must be gone"
        );
        assert!(!staging.exists(), "staging is renamed, not copied");
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .expect("read scratch dir")
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".old."))
            .collect();
        assert!(
            leftovers.is_empty(),
            "the backup must be deleted after a successful install: {leftovers:?}"
        );
    }

    #[test]
    fn install_staged_restores_the_previous_snapshot_when_the_rename_fails() {
        let dir = TempDir::new("install-fail");
        let dest = dir.join("model");
        std::fs::create_dir_all(&dest).expect("create previous install");
        std::fs::write(dest.join("keep.txt"), b"keep").expect("write old file");

        // A staging path that does not exist makes rename() fail *after* the
        // previous install has been moved aside.
        let missing = dir.join("model.partial.404");
        let err = super::install_staged(&missing, &dest).expect_err("rename must fail");
        assert!(err.contains("failed to install"), "got: {err}");
        assert!(
            dest.join("keep.txt").is_file(),
            "the previous install must be restored, not lost: {err}"
        );
    }
}
