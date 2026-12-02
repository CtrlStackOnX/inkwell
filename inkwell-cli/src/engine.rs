//! High-level inference engine wrapping `Runner`, `Tokenizer`, and `Sampler`.

use crate::chat_template::{InklingStreamParser, StreamChannel, TokenAction};
use inkwell_core::InklingConfig;
use inkwell_gguf::GgufFile;
use inkwell_run::runner::Runner;
use inkwell_sampler::{apply_penalties, Penalties, Rng, Sampler};
use inkwell_tokenizer::Tokenizer;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Sampling and stop controls for one generation request.
#[derive(Debug, Clone)]
pub struct GenParams {
    /// Maximum tokens to generate.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = fast greedy path).
    pub temperature: f32,
    /// Nucleus sampling threshold (`1.0` = disabled).
    pub top_p: f32,
    /// Top-k sampling cap (`0` = disabled).
    pub top_k: usize,
    /// Min-p threshold (`0.0` = disabled).
    pub min_p: f32,
    /// Repetition penalty (`1.0` = disabled).
    pub repeat_penalty: f32,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Stop strings (generation halts when output ends with any stop string).
    pub stop: Vec<String>,
    /// When true, parse Inkling-2 `<|content_thinking|>` / `<|content_text|>` framing.
    pub chat_mode: bool,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.0,
            seed: None,
            stop: Vec::new(),
            chat_mode: true,
        }
    }
}

/// One streamed delta piece.
#[derive(Debug, Clone)]
pub enum GenChunk {
    /// Visible assistant / completion text.
    Content(String),
    /// Reasoning text (`<|content_thinking|>`).
    Reasoning(String),
}

/// Completed generation summary.
#[derive(Debug, Clone)]
pub struct GenStats {
    /// Full prompt length in tokens (API usage accounting).
    pub prompt_tokens: usize,
    /// Prompt tokens newly processed during this call after KV-prefix reuse.
    pub prefilled_tokens: usize,
    /// Number of tokens generated.
    pub completion_tokens: usize,
    /// Wall-clock prefill time in milliseconds.
    pub prefill_ms: f64,
    /// Wall-clock decode time in milliseconds.
    pub decode_ms: f64,
    /// OpenAI `finish_reason`: `"stop"` or `"length"`.
    pub finish_reason: &'static str,
}

impl GenStats {
    /// Prefill throughput in tokens/sec.
    #[must_use]
    pub fn prefill_tps(&self) -> f64 {
        if self.prefill_ms > 0.0 {
            self.prefilled_tokens as f64 / (self.prefill_ms * 1e-3)
        } else {
            0.0
        }
    }

    /// Decode throughput in tokens/sec.
    #[must_use]
    pub fn decode_tps(&self) -> f64 {
        if self.decode_ms > 0.0 {
            self.completion_tokens as f64 / (self.decode_ms * 1e-3)
        } else {
            0.0
        }
    }
}

/// Bytes of the current chunk that precede the first stop-string occurrence
/// in the accumulated tail. `current_text` has not been emitted yet, while the
/// earlier tail bytes have; therefore a match starting in those earlier bytes
/// leaves zero bytes to emit from this chunk.
fn stop_prefix_len(content_tail: &str, current_text: &str, stops: &[String]) -> Option<usize> {
    let hit = stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| content_tail.find(s.as_str()).map(|pos| (pos, s.len())))
        .min_by_key(|(pos, _)| *pos)?;
    let current_start = content_tail.len().saturating_sub(current_text.len());
    let mut keep = hit.0.saturating_sub(current_start).min(current_text.len());
    while keep > 0 && !current_text.is_char_boundary(keep) {
        keep -= 1;
    }
    Some(keep)
}

/// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences across tokens.
#[derive(Debug, Default)]
struct Utf8StreamDecoder {
    buf: Vec<u8>,
}

impl Utf8StreamDecoder {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.buf.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(s) => {
                    out.push_str(s);
                    self.buf.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.buf[..valid]).expect("valid prefix"),
                        );
                    }
                    match e.error_len() {
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.buf.drain(..valid + bad);
                        }
                        None => {
                            self.buf.drain(..valid);
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    fn flush(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }
}

/// Loaded model runner + tokenizer ready for interactive or HTTP serving.
#[derive(Debug)]
pub struct Engine {
    runner: Runner,
    tokenizer: Tokenizer,
    model_id: String,
    max_ctx: usize,
    /// Exact sequence of token ids currently committed in the runner's KV cache + conv state.
    cached_ids: Vec<u32>,
    /// Keep backing mmaps alive while `runner` holds raw pointers into them (e.g. `embd_src`).
    /// Declared after `runner` so `runner` drops first.
    _gguf: Option<GgufFile>,
    _st_repo: Option<inkwell_st::StRepo>,
}

const LEGACY_GGUF_SIDECAR: &str = "Inkling-2-Mini-UD-IQ2_XXS.gguf";

/// Ordered automatic tokenizer candidates for an EXL3 model directory.
fn auto_tokenizer_candidates(dir: &Path) -> Vec<std::path::PathBuf> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    let home_dir = Path::new(&home).join("models/inkling");
    let mut out = vec![
        dir.join("tokenizer.json"),
        dir.join(LEGACY_GGUF_SIDECAR),
        home_dir.join("tokenizer.json"),
        home_dir.join(LEGACY_GGUF_SIDECAR),
    ];
    out.dedup();
    out
}

/// Returns true if an EXL3 model directory has a discoverable tokenizer source
/// (matching [`load_tokenizer_for_dir`]: explicit `INKWELL_TOK_GGUF` override if set,
/// or any existing automatic candidate in the dir or `~/models/inkling`).
#[must_use]
pub fn dir_has_tokenizer(dir: &Path) -> bool {
    if let Ok(env_path) = std::env::var("INKWELL_TOK_GGUF") {
        if !env_path.trim().is_empty() {
            return Path::new(&env_path).is_file();
        }
    }
    auto_tokenizer_candidates(dir).iter().any(|p| p.is_file())
}

fn load_tokenizer_from_path(path: &Path) -> Result<Tokenizer, String> {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        let _g = inkwell_run::prof::guard("tokenizer");
        return Tokenizer::from_hf_json(path)
            .map_err(|e| format!("failed to load tokenizer from {}: {e}", path.display()));
    }
    let gg = {
        let _g = inkwell_run::prof::guard("gguf_open");
        GgufFile::open(path)
            .map_err(|e| format!("failed to open tokenizer GGUF {}: {e}", path.display()))?
    };
    let _g = inkwell_run::prof::guard("tokenizer");
    Tokenizer::from_gguf(&gg)
        .map_err(|e| format!("failed to load tokenizer from {}: {e}", path.display()))
}

/// Load a tokenizer for an EXL3 model directory.
///
/// Lookup order:
/// 1. `INKWELL_TOK_GGUF` environment variable (strict override; supports `.json` or `.gguf`)
/// 2. `<dir>/tokenizer.json` (bundled with Hugging Face EXL3 repos)
/// 3. `<dir>/Inkling-2-Mini-UD-IQ2_XXS.gguf` (legacy GGUF sidecar)
/// 4. `~/models/inkling/tokenizer.json` or `~/models/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf`
pub fn load_tokenizer_for_dir(dir: &Path) -> Result<Tokenizer, String> {
    load_tokenizer_for_dir_with_limit(dir, Some(InklingConfig::rexl3().vocab_unpadded))
}

fn load_tokenizer_for_dir_with_limit(dir: &Path, max_vocab: Option<u32>) -> Result<Tokenizer, String> {
    let validate_vocab = |path: &Path, tok: Tokenizer| -> Result<Tokenizer, String> {
        if let Some(limit) = max_vocab {
            if tok.n_tokens() > limit {
                return Err(format!(
                    "tokenizer {} vocabulary size ({}) exceeds model embedding table ({limit})",
                    path.display(),
                    tok.n_tokens(),
                ));
            }
        }
        Ok(tok)
    };

    if let Ok(env_path) = std::env::var("INKWELL_TOK_GGUF") {
        if !env_path.trim().is_empty() {
            let p = Path::new(&env_path);
            if !p.is_file() {
                return Err(format!(
                    "INKWELL_TOK_GGUF points to missing file: {}",
                    p.display()
                ));
            }
            return load_tokenizer_from_path(p).and_then(|tok| validate_vocab(p, tok));
        }
    }

    let mut errors = Vec::new();
    for cand in auto_tokenizer_candidates(dir) {
        if cand.is_file() {
            match load_tokenizer_from_path(&cand).and_then(|tok| validate_vocab(&cand, tok)) {
                Ok(tok) => return Ok(tok),
                Err(e) => errors.push(e),
            }
        }
    }

    let local_json = dir.join("tokenizer.json");
    let local_gguf = dir.join(LEGACY_GGUF_SIDECAR);
    let mut msg = format!(
        "no usable tokenizer found for EXL3 model directory {}.\n\
         Expected one of:\n\
         - {} (recommended; included in Hugging Face EXL3 repos)\n\
         - {} (legacy GGUF sidecar)\n\
         - INKWELL_TOK_GGUF=/path/to/tokenizer.json (or .gguf)",
        dir.display(),
        local_json.display(),
        local_gguf.display(),
    );
    if !errors.is_empty() {
        msg.push_str("\nAttempted sources failed:");
        for err in errors {
            msg.push_str("\n  - ");
            msg.push_str(&err);
        }
    }
    Err(msg)
}

impl Engine {
    /// Load a model directory (EXL3 safetensors + `tokenizer.json` or GGUF sidecar) or standalone `.gguf`.
    pub fn load(model_path: &str, max_ctx: usize) -> Result<Self, String> {
        inkwell_run::prof::init();
        inkwell_cuda::check_cuda_compat()?;
        let p = Path::new(model_path);
        let is_dir = p.is_dir();
        let (gg_opt, tokenizer, cfg) = if is_dir {
            let cfg = InklingConfig::rexl3();
            let tokenizer = load_tokenizer_for_dir_with_limit(p, Some(cfg.vocab_unpadded))?;
            inkwell_run::prof::mark("tokenizer_done");
            (None, tokenizer, cfg)
        } else {
            let gg = {
                let _g = inkwell_run::prof::guard("gguf_open");
                GgufFile::open(model_path)
                    .map_err(|e| format!("failed to open GGUF {model_path}: {e}"))?
            };
            let tokenizer = {
                let _g = inkwell_run::prof::guard("tokenizer");
                Tokenizer::from_gguf(&gg).map_err(|e| format!("failed to load tokenizer: {e}"))?
            };
            inkwell_run::prof::mark("tokenizer_done");
            let cfg = InklingConfig::from_gguf(&gg)
                .map_err(|e| format!("invalid GGUF config: {e}"))?;
            (Some(gg), tokenizer, cfg)
        };
        let model_id = p
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("inkling-2-mini")
            .to_owned();

        if tokenizer.n_tokens() > cfg.vocab_unpadded {
            return Err(format!(
                "tokenizer vocabulary size ({}) exceeds model embedding table ({})",
                tokenizer.n_tokens(),
                cfg.vocab_unpadded
            ));
        }

        let max_ctx_i64 = i64::try_from(max_ctx).map_err(|_| "max_ctx overflow".to_owned())?;
        let mut st_repo_opt = None;
        let runner = if is_dir {
            let repo = {
                let _g = inkwell_run::prof::guard("strepo_open");
                inkwell_st::StRepo::open(model_path)
                    .map_err(|e| format!("failed to open safetensors repo {model_path}: {e}"))?
            };
            inkwell_run::prof::mark("strepo_done");
            let mut r = Runner::load_st(&repo, &cfg, max_ctx_i64);
            r.set_loopcd_ctrl_mask(&tokenizer.control_token_mask(cfg.vocab_unpadded as usize));
            st_repo_opt = Some(repo);
            r
        } else {
            let gg = gg_opt.as_ref().expect("standalone gguf loaded");
            Runner::load(gg, &cfg, max_ctx_i64)
        };

        inkwell_run::prof::mark("engine_ready");
        Ok(Self {
            runner,
            tokenizer,
            model_id,
            max_ctx,
            cached_ids: Vec::new(),
            _gguf: gg_opt,
            _st_repo: st_repo_opt,
        })
    }

    /// Model identifier exposed in CLI headers and `/v1/models`.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Configured maximum context length.
    #[must_use]
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Access the loaded tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Run prefill + decode for `prompt_ids`, invoking `on_chunk` for each decoded piece.
    /// Return `false` from `on_chunk` to abort early (e.g., client disconnected).
    pub fn generate<F>(
        &mut self,
        prompt_ids: &[u32],
        params: &GenParams,
        mut on_chunk: F,
    ) -> Result<GenStats, String>
    where
        F: FnMut(GenChunk) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err("prompt cannot be empty".to_owned());
        }
        if prompt_ids.len() >= self.max_ctx {
            return Err(format!(
                "prompt length ({}) exceeds max_ctx ({})",
                prompt_ids.len(),
                self.max_ctx
            ));
        }

        let prompt_len = prompt_ids.len();
        // Reuse existing KV + conv state when the new prompt strictly extends the
        // exact token sequence already committed on the GPU (multi-turn chat / serve).
        let can_reuse = !self.cached_ids.is_empty()
            && self.cached_ids.len() < prompt_len
            && prompt_ids.starts_with(&self.cached_ids);

        let start_pos = if can_reuse {
            self.cached_ids.len()
        } else {
            self.runner.reset();
            self.cached_ids.clear();
            0
        };

        let t_prefill = Instant::now();
        let mut pos: i64 = start_pos as i64;
        if start_pos < prompt_len - 1 {
            let delta = &prompt_ids[start_pos..prompt_len - 1];
            let prefill_min: usize = std::env::var("INKWELL_PREFILL_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(24);
            let use_chunked =
                std::env::var_os("INKWELL_NO_PREFILL").is_none() && delta.len() >= prefill_min;
            if use_chunked {
                let _ = self.runner.prefill_chunked(delta, pos);
                pos += delta.len() as i64;
            } else {
                for &tid in delta {
                    self.runner.step_prompt_state(tid, pos);
                    pos += 1;
                }
            }
            self.cached_ids.extend_from_slice(delta);
            self.runner.clear_step_cache();
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
        let prefilled_tokens = (prompt_len - 1).saturating_sub(start_pos) + 1;

        let t_decode = Instant::now();
        let max_gen = params
            .max_tokens
            .min(self.max_ctx.saturating_sub(prompt_len));
        let seed = params.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(42, |d| d.as_nanos() as u64)
        });
        let mut rng = Rng::new(seed);
        let sampler = Sampler {
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            temperature: params.temperature,
        };
        let penalties = Penalties {
            repeat: params.repeat_penalty,
            frequency: 0.0,
            presence: 0.0,
            last_n: 64,
        };
        let fast_greedy = params.temperature == 0.0 && (params.repeat_penalty - 1.0).abs() < 1e-6;
        let mut parser = InklingStreamParser::new(&self.tokenizer);
        let eos_id = self.tokenizer.eos_id();
        let eot_id = self.tokenizer.token_id("<|endoftext|>");

        let mut content_dec = Utf8StreamDecoder::default();
        let mut reasoning_dec = Utf8StreamDecoder::default();
        let mut recent: Vec<u32> = Vec::with_capacity(max_gen.min(256));
        let mut content_tail = String::new();
        let max_stop_len = params.stop.iter().map(String::len).max().unwrap_or(0);

        let mut cur_id = prompt_ids[prompt_len - 1];
        let mut completion_tokens = 0usize;
        let mut finish_reason = "length";

        for _ in 0..max_gen {
            let next_id = if fast_greedy {
                self.runner.step_id(cur_id, pos)
            } else {
                let mut logits = self.runner.step(cur_id, pos);
                apply_penalties(&mut logits, &recent, &penalties);
                sampler.sample(&logits, &mut rng)
            };
            self.cached_ids.push(cur_id);
            pos += 1;
            cur_id = next_id;
            completion_tokens += 1;
            recent.push(next_id);

            let action = if params.chat_mode {
                parser.feed(next_id)
            } else if next_id == eos_id || eot_id == Some(next_id) {
                TokenAction::Stop
            } else {
                TokenAction::Emit(StreamChannel::Content)
            };

            match action {
                TokenAction::Stop => {
                    finish_reason = "stop";
                    break;
                }
                TokenAction::Skip => continue,
                TokenAction::Emit(channel) => {
                    let bytes = self
                        .tokenizer
                        .decode_bytes(next_id)
                        .map_err(|e| format!("decode error: {e}"))?;
                    let text = match channel {
                        StreamChannel::Content => content_dec.push(&bytes),
                        StreamChannel::Reasoning => reasoning_dec.push(&bytes),
                    };
                    if text.is_empty() {
                        continue;
                    }
                    if channel == StreamChannel::Content && !params.stop.is_empty() {
                        content_tail.push_str(&text);
                        if let Some(keep) = stop_prefix_len(&content_tail, &text, &params.stop) {
                            if keep > 0 && !on_chunk(GenChunk::Content(text[..keep].to_owned())) {
                                finish_reason = "stop";
                                break;
                            }
                            finish_reason = "stop";
                            break;
                        }
                        if content_tail.len() > max_stop_len + 64 {
                            let trim = content_tail.len() - (max_stop_len + 32);
                            let idx = content_tail
                                .char_indices()
                                .find(|(i, _)| *i >= trim)
                                .map_or(0, |(i, _)| i);
                            content_tail.drain(..idx);
                        }
                    }
                    let keep_going = match channel {
                        StreamChannel::Content => on_chunk(GenChunk::Content(text)),
                        StreamChannel::Reasoning => on_chunk(GenChunk::Reasoning(text)),
                    };
                    if !keep_going {
                        finish_reason = "stop";
                        break;
                    }
                }
            }
        }

        let rem_r = reasoning_dec.flush();
        if !rem_r.is_empty() {
            let _ = on_chunk(GenChunk::Reasoning(rem_r));
        }
        let rem_c = content_dec.flush();
        if !rem_c.is_empty() {
            let _ = on_chunk(GenChunk::Content(rem_c));
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
        Ok(GenStats {
            prompt_tokens: prompt_len,
            prefilled_tokens,
            completion_tokens,
            prefill_ms,
            decode_ms,
            finish_reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{stop_prefix_len, GenStats};

    #[test]
    fn usage_prompt_tokens_is_full_prompt_while_prefill_rate_uses_delta() {
        let stats = GenStats {
            prompt_tokens: 120,
            prefilled_tokens: 30,
            completion_tokens: 7,
            prefill_ms: 10.0,
            decode_ms: 14.0,
            finish_reason: "stop",
        };
        assert_eq!(stats.prompt_tokens, 120);
        assert!((stats.prefill_tps() - 3000.0).abs() < 1e-9);
    }

    #[test]
    fn stop_string_can_end_inside_a_token_chunk() {
        let tail = "hello STOP extra";
        assert_eq!(
            stop_prefix_len(tail, "lo STOP extra", &["STOP".to_owned()]),
            Some(3)
        );
    }

    #[test]
    fn stop_string_spanning_chunks_emits_no_extra_text() {
        let tail = "abc STOPxyz";
        assert_eq!(
            stop_prefix_len(tail, "OPxyz", &["STOP".to_owned()]),
            Some(0)
        );
    }

    #[test]
    fn no_stop_string_keeps_streaming() {
        let tail = "abcdef";
        assert_eq!(stop_prefix_len(tail, "def", &["STOP".to_owned()]), None);
    }

    #[test]
    fn missing_tokenizer_error_names_expected_files_and_env() {
        let dir = std::path::Path::new("/nonexistent-inkwell-test-dir-for-tok");
        if std::env::var_os("INKWELL_TOK_GGUF").is_none()
            && !std::path::Path::new(&format!(
                "{}/models/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf",
                std::env::var("HOME").unwrap_or_default()
            ))
            .is_file()
        {
            let err = super::load_tokenizer_for_dir(dir).expect_err("missing tokenizer");
            assert!(err.contains("tokenizer.json"), "err={err}");
            assert!(err.contains("Inkling-2-Mini-UD-IQ2_XXS.gguf"), "err={err}");
            assert!(err.contains("INKWELL_TOK_GGUF"), "err={err}");
        }
    }
}
