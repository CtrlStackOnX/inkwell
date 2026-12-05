//! Local EXL3 model discovery and curated Hugging Face EXL3 preset downloader.

use crate::cli_ui::ansi::{color, BOLD, CYAN, DIM, GREEN, RESET, YELLOW};
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

/// A curated Hugging Face EXL3 model preset.
#[derive(Debug, Clone, Copy)]
pub struct HfPreset {
    /// Short local directory slug under `~/models/`.
    pub slug: &'static str,
    /// Hugging Face repository ID (`owner/repo`).
    pub repo_id: &'static str,
    /// Human-readable quantization / footprint note.
    pub detail: &'static str,
    /// Approximate download size.
    pub size_label: &'static str,
    /// SHA-256 of `model.safetensors.index.json` (used for fast local deduplication).
    pub index_sha256: &'static str,
}

/// Curated EXL3-only presets for v0.1.
pub const EXL3_PRESETS: &[HfPreset] = &[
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
pub struct LocalModel {
    /// Directory name.
    pub name: String,
    /// Absolute path.
    pub path: PathBuf,
    /// Total bytes of non-symlink `.safetensors` shards in this directory.
    pub size_bytes: u64,
    /// SHA-256 of `model.safetensors.index.json`.
    pub index_sha256: String,
    /// Matched curated preset (when SHA-256 matches).
    pub matched_preset: Option<&'static HfPreset>,
}

/// Root directory where local models live (`$INKWELL_MODELS_DIR` or `~/models`).
#[must_use]
pub fn models_dir() -> PathBuf {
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
pub fn sha256_hex(data: &[u8]) -> String {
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
pub fn discover_local_exl3() -> Vec<LocalModel> {
    let root = models_dir();
    let Ok(rd) = fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if is_exl3_dir(&p) {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_owned();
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
    format!("{gib:.1} GB")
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
        if std::env::var("INKWELL_VISION").as_deref() == Ok("1") {
            Self::On
        } else {
            Self::Off
        }
    }

    fn label(self, tty: bool) -> String {
        match self {
            Self::On => format!("{}[vision: ON]{}", color(tty, GREEN), color(tty, RESET)),
            Self::Off => format!("{}[vision: OFF]{}", color(tty, DIM), color(tty, RESET)),
        }
    }
}

fn render_catalog(local: &[LocalModel], available: &[&HfPreset], vision: VisionTower) {
    let tty = io::stdout().is_terminal();
    let root = models_dir();
    let v_tag = vision.label(tty);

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

/// Download a curated Hugging Face EXL3 preset into `~/models/<slug>`.
///
/// Tries `hf`, then the older `huggingface-cli`. A failed download removes the
/// partial directory, and a successful one is only accepted once the snapshot
/// really is the preset the catalog advertises.
pub fn download_preset(preset: &HfPreset) -> Result<PathBuf, String> {
    let dest = models_dir().join(preset.slug);
    fs::create_dir_all(&dest)
        .map_err(|e| format!("failed to create {}: {e}", dest.display()))?;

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
                &dest.to_string_lossy(),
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
        if status.success() {
            return verify_download(preset, dest);
        }
        last_error = Some(format!(
            "{cli} download failed for {} ({status}); check network or `{cli} auth login`",
            preset.repo_id
        ));
        break;
    }

    // Never leave a half-populated directory that later scans as a valid model.
    let _ = fs::remove_dir_all(&dest);
    Err(last_error.unwrap_or_else(|| {
        format!(
            "neither `hf` nor `huggingface-cli` was found in PATH.\nInstall with: pip install -U huggingface_hub\nThen run: hf download {} --local-dir {}",
            preset.repo_id,
            dest.display()
        )
    }))
}

/// Check a finished download against the preset's catalog hash.
fn verify_download(preset: &HfPreset, dest: PathBuf) -> Result<PathBuf, String> {
    let got = index_sha256(&dest);
    if got == preset.index_sha256 {
        return Ok(dest);
    }
    let _ = fs::remove_dir_all(&dest);
    let actual = if got.is_empty() {
        "missing model.safetensors.index.json".to_owned()
    } else {
        got
    };
    Err(format!(
        "downloaded {} does not match preset {}: expected index SHA-256 {}, got {actual}",
        preset.repo_id, preset.slug, preset.index_sha256
    ))
}

/// Selection returned by the interactive model picker.
#[derive(Debug, Clone)]
pub struct ModelChoice {
    /// Local path to the selected (or freshly downloaded) EXL3 model directory.
    pub path: String,
    /// Soft vision-tower toggle state (`false` by default in v0.1).
    pub vision_enabled: bool,
}

/// Reject an empty catalog before the picker can index into it.
///
/// With zero entries the default choice (`1`) used to fall through to
/// `available[0]` and panic; an empty catalog is a plain user error.
fn ensure_catalog_non_empty(total: usize) -> Result<(), String> {
    if total == 0 {
        return Err(format!(
            "no EXL3 models found in {} and no preset matches this platform; pass <model> or set INKWELL_MODELS_DIR",
            models_dir().display()
        ));
    }
    Ok(())
}

/// Interactive selector used when `inkwell serve` or `inkwell chat` is invoked without `<model>`.
pub fn select_or_download_model() -> Result<ModelChoice, String> {
    let tty = io::stdout().is_terminal();
    let local = discover_local_exl3();
    let available = missing_presets(&local);
    let mut vision_enabled = VisionTower::from_env() == VisionTower::On;

    let total = local.len() + available.len();
    if !io::stdin().is_terminal() {
        render_catalog(&local, &available, VisionTower::from_env());
        if let Some(first) = local.first() {
            return Ok(ModelChoice {
                path: first.path.to_string_lossy().into_owned(),
                vision_enabled,
            });
        }
        return Err("no local EXL3 models found and stdin is not interactive; pass <model> or run in a terminal".to_owned());
    }
    ensure_catalog_non_empty(total)?;

    let default_idx = 1usize;
    loop {
        let vision = if vision_enabled {
            VisionTower::On
        } else {
            VisionTower::Off
        };
        render_catalog(&local, &available, vision);
        print!(
            "{}Select model [1-{total}] (default {default_idx}, v=toggle vision, q=quit):{} ",
            color(tty, BOLD),
            color(tty, RESET)
        );
        let _ = io::stdout().flush();
        let mut line = String::new();
        let n = io::stdin()
            .read_line(&mut line)
            .map_err(|e| format!("failed to read selection: {e}"))?;
        if n == 0 {
            return Err("cancelled".to_owned());
        }
        let s = line.trim();
        if s.eq_ignore_ascii_case("q") || s.eq_ignore_ascii_case("quit") {
            return Err("cancelled".to_owned());
        }
        if s.eq_ignore_ascii_case("v") || s.eq_ignore_ascii_case("vision") {
            vision_enabled = !vision_enabled;
            continue;
        }
        let choice: usize = if s.is_empty() {
            default_idx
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
            vision_enabled,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{ensure_catalog_non_empty, sha256_file, sha256_hex};
    use std::path::PathBuf;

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
        let dir = std::env::temp_dir().join(format!(
            "inkwell-sha-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path: PathBuf = dir.join("payload.bin");
        // 40 bytes -> one 4-byte block then the 64 KiB read buffer tail.
        std::fs::write(&path, b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
            .expect("write payload");
        assert_eq!(
            sha256_file(&path).expect("hash file"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert!(sha256_file(&dir.join("missing.bin")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_catalog_is_an_error_not_a_panic() {
        let err = ensure_catalog_non_empty(0).expect_err("empty catalog must be rejected");
        assert!(err.contains("no EXL3 models found"), "unexpected: {err}");
        assert!(ensure_catalog_non_empty(1).is_ok());
    }
}
