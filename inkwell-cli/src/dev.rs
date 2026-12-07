//! Legacy developer / benchmark harness for `inkwell <model> <mode> [args]`.
//!
//! Everything here predates `run` / `chat` / `serve`: KV-plan sizing, graph op
//! census, model layout dumps, expert-pager simulation, sampler throughput, and
//! the raw end-to-end decode experiments (environment driven). It lives in its
//! own module so the CLI entry point stays readable; the modes themselves are
//! unchanged.

// Developer-only harness: throughput counters and vocab arithmetic are
// deliberately lossy `as` casts, and the env-driven experiment modes assert on
// developer-supplied inputs rather than returning errors.
#![allow(
    clippy::cast_lossless,
    clippy::chunks_exact_to_as_chunks,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::unwrap_used
)]

use crate::engine::TOKENIZER_GGUF;
use crate::{run_on_big_stack, CliError};
use inkwell_core::InklingConfig;
use inkwell_gguf::GgufFile;
use inkwell_tokenizer::Tokenizer;

/// Open the GGUF the legacy modes read: the model file itself, or the tokenizer
/// sidecar when `path` is an EXL3 safetensors directory.
fn open_gguf(path: &str) -> Result<GgufFile, String> {
    let st_dir = std::path::Path::new(path).is_dir();
    let gguf = if st_dir {
        std::env::var("INKWELL_TOK_GGUF").unwrap_or_else(|_| format!("{path}/{TOKENIZER_GGUF}"))
    } else {
        path.to_owned()
    };
    GgufFile::open(&gguf).map_err(|e| {
        if st_dir {
            format!("failed to open GGUF tokenizer sidecar {gguf}: {e}")
        } else {
            format!("failed to open GGUF {gguf}: {e}")
        }
    })
}

fn load_tokenizer(g: &GgufFile) -> Result<Tokenizer, String> {
    Tokenizer::from_gguf(g).map_err(|e| format!("failed to load tokenizer: {e}"))
}

/// One legacy harness mode, with its value arguments already consumed.
#[derive(Debug)]
enum Mode {
    /// No mode given: print the model summary and exit.
    Summary,
    Run,
    Types,
    Graph,
    SampleBench,
    Pager,
    Kv,
    Model,
    TokBench,
    Tok(String),
    EncodeFile { input: String, output: String },
    DecodeFile { input: String, output: String },
}

/// Every mode `inkwell <model> <mode>` accepts, for usage errors.
const MODE_LIST: &str = "--run, --types, --graph, --samplebench, --pager, --kv, --model, \
                        --tokbench, --tok <text>, --encode-file <in> <out>, \
                        --decode-file <in> <out>";

/// Parse the mode and its arguments before the model is opened.
///
/// Opening a GGUF, resolving the config, and printing the dump used to happen
/// first, so a typo cost a multi-GB mmap and a screen of output. Validating argv
/// up front fails instantly with a usage error (exit 2).
fn parse_mode(
    mode: Option<String>,
    args: &mut std::vec::IntoIter<String>,
    path: &str,
) -> Result<Mode, CliError> {
    let Some(mode) = mode else {
        return Ok(Mode::Summary);
    };
    let mut take = |flag: &str| {
        args.next().ok_or_else(|| {
            CliError::usage(format!("{flag} needs an argument\nvalid modes: {MODE_LIST}"))
        })
    };
    match mode.as_str() {
        "--run" => Ok(Mode::Run),
        "--types" => Ok(Mode::Types),
        "--graph" => Ok(Mode::Graph),
        "--samplebench" => Ok(Mode::SampleBench),
        "--pager" => Ok(Mode::Pager),
        "--kv" => Ok(Mode::Kv),
        "--model" => Ok(Mode::Model),
        "--tokbench" => Ok(Mode::TokBench),
        "--tok" => Ok(Mode::Tok(take("--tok <text>")?)),
        "--encode-file" => {
            let input = take("--encode-file <text-file> <ids-file>")?;
            let output = take("--encode-file <text-file> <ids-file>")?;
            Ok(Mode::EncodeFile { input, output })
        }
        "--decode-file" => {
            let input = take("--decode-file <ids-file> <text-file>")?;
            let output = take("--decode-file <ids-file> <text-file>")?;
            Ok(Mode::DecodeFile { input, output })
        }
        other => Err(CliError::usage(format!(
            "unknown mode for {path}: {other}\nvalid modes: {MODE_LIST}"
        ))),
    }
}

/// Run one legacy mode for `path`. Usage mistakes exit 2, failures exit 1.
pub fn run_legacy(path: String, mut args: std::vec::IntoIter<String>) -> Result<(), CliError> {
    let mode = parse_mode(args.next(), &mut args, &path)?;
    inkwell_run::prof::init();
    let st_dir = std::path::Path::new(&path).is_dir();
    let g = {
        let _g = inkwell_run::prof::guard("gguf_open");
        open_gguf(&path)?
    };
    inkwell_run::prof::mark("gguf_done");
    let cfg = if st_dir {
        InklingConfig::rexl3()
    } else {
        InklingConfig::from_gguf(&g).map_err(|e| format!("invalid GGUF config: {e}"))?
    };
    // Diagnostics go to stderr: `--tok`/`--encode-file` write machine-readable
    // results to stdout, and a config dump in front of them breaks every script
    // that parses the output.
    eprintln!("{cfg:?}");
    eprintln!("visits/token: {}", cfg.n_visits());
    let mut total = 0u64;
    for t in g.tensors.values() {
        total += t.nbytes;
    }
    eprintln!(
        "tensors: {}, weights {} MiB",
        g.tensors.len(),
        total / 1_048_576
    );

    match mode {
        Mode::Summary => Ok(()),
        Mode::EncodeFile { input, output } => encode_file(&g, &input, &output),
        Mode::DecodeFile { input, output } => decode_file(&g, &input, &output),
        // deep ggml graphs (48 visits) overflow the default 8 MB stack in
        // ggml_build_forward_expand's recursive DFS — run on a big-stack thread
        Mode::Run => run_on_big_stack(move || run_e2e(&g, &cfg, &path)).map_err(CliError::runtime),
        Mode::Types => {
            print_types(&g);
            Ok(())
        }
        Mode::Graph => {
            dump_graph(&cfg);
            Ok(())
        }
        Mode::SampleBench => {
            sample_bench(&cfg);
            Ok(())
        }
        Mode::Pager => bench_pager(&g, &cfg).map_err(CliError::runtime),
        Mode::Kv => {
            dump_kv(&cfg);
            Ok(())
        }
        Mode::Model => dump_model(&g).map_err(CliError::runtime),
        Mode::TokBench => bench_tok(&g, 1000).map_err(CliError::runtime),
        Mode::Tok(text) => {
            let tok = load_tokenizer(&g).map_err(CliError::runtime)?;
            let ids = tok.encode(&text);
            println!("n={} ids={ids:?}", ids.len());
            let back = tok
                .decode(&ids)
                .map_err(|e| CliError::runtime(format!("decode error: {e}")))?;
            println!("roundtrip: {back:?}");
            Ok(())
        }
    }
}

fn encode_file(g: &GgufFile, input: &str, output: &str) -> Result<(), CliError> {
    let text = std::fs::read_to_string(input)
        .map_err(|e| CliError::runtime(format!("failed to read {input}: {e}")))?;
    let ids = load_tokenizer(g).map_err(CliError::runtime)?.encode(&text);
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    std::fs::write(output, bytes)
        .map_err(|e| CliError::runtime(format!("failed to write {output}: {e}")))
}

fn decode_file(g: &GgufFile, input: &str, output: &str) -> Result<(), CliError> {
    let ids = read_ids_file(std::ffi::OsStr::new(input)).map_err(CliError::runtime)?;
    let text = load_tokenizer(g)
        .map_err(CliError::runtime)?
        .decode(&ids)
        .map_err(|e| CliError::runtime(format!("decode error: {e}")))?;
    std::fs::write(output, text)
        .map_err(|e| CliError::runtime(format!("failed to write {output}: {e}")))
}

fn print_types(g: &GgufFile) {
    let mut census = std::collections::BTreeMap::new();
    for t in g.tensors.values() {
        let entry = census.entry(t.ggml_type).or_insert((0usize, 0u64));
        entry.0 += 1;
        entry.1 += t.nbytes;
    }
    for (ty, (count, bytes)) in census {
        println!("type {ty}: {count} tensors, {} MiB", bytes / (1 << 20));
    }
}

fn bench_tok(g: &GgufFile, iters: u32) -> Result<(), String> {
    use std::time::Instant;
    let tok = load_tokenizer(g)?;
    let text = "The quick brown fox jumps over the lazy dog. 42 + 17 = 59. def main():\n    print('hello world') # comment\n";
    let t = Instant::now();
    let mut n = 0;
    for _ in 0..iters {
        n += tok.encode(text).len();
    }
    let d = t.elapsed();
    println!(
        "encode: {} chars -> {} toks/iter, {:?} total, {:.0} tok/s",
        text.len(),
        n / (iters.max(1) as usize),
        d,
        n as f64 / d.as_secs_f64()
    );
    let ids = tok.encode(text);
    let t = Instant::now();
    for _ in 0..iters {
        let decoded = tok
            .decode(&ids)
            .map_err(|e| format!("decode error: {e}"))?;
        std::hint::black_box(decoded);
    }
    let d = t.elapsed();
    println!(
        "decode: {:?} total, {:.0} tok/s",
        d,
        (iters as usize * ids.len()) as f64 / d.as_secs_f64()
    );
    Ok(())
}

fn dump_kv(cfg: &InklingConfig) {
    use inkwell_kv::{KvPlan, KvType, Share};
    println!(
        "{:>10} {:>6} {:>7} {:>8} {:>10} {:>10} {:>6}",
        "ctx", "kv", "loop", "arenas", "swa MiB", "full MiB", "total"
    );
    for ctx in [4_096usize, 32_768, 131_072, 262_144] {
        for (ty, tn) in [(KvType::F8E4m3, "fp8"), (KvType::Bf16, "bf16")] {
            for share in [Share::PerPass, Share::LoopShared] {
                let p = KvPlan::new(cfg, ctx, ty, share);
                println!(
                    "{:>10} {:>6} {:>7} {:>8} {:>10} {:>10} {:>6}",
                    ctx,
                    tn,
                    if share == Share::LoopShared {
                        "shared"
                    } else {
                        "passes"
                    },
                    p.arenas.len(),
                    p.swa_bytes() / 1_048_576,
                    p.full_bytes() / 1_048_576,
                    p.total_bytes() / 1_048_576
                );
            }
        }
    }
}

fn dump_model(g: &GgufFile) -> Result<(), String> {
    let m = inkwell_model::ModelWeights::from_gguf(g)
        .map_err(|e| format!("failed to load model weights: {e}"))?;
    println!("layers: {} | global ok", m.layers.len());
    println!(
        "total: {} MiB | experts: {} MiB ({:.1}%)",
        m.total_bytes() / 1_048_576,
        m.expert_bytes() / 1_048_576,
        100.0 * m.expert_bytes() as f64 / (m.total_bytes().max(1) as f64)
    );
    Ok(())
}

/// Simulated decode through the pager: each layer picks 8 experts,
/// each slot of the previous token's selection is reused with
/// probability RHO (temporal locality), else uniform. Draft-window
/// prefetch uses the same predictor as upstream (`prev_sel`).
const RHO: u64 = 55; // % chance an expert repeats from previous token
const N_TOK: u64 = 300;

fn bench_pager(g: &GgufFile, cfg: &InklingConfig) -> Result<(), String> {
    use inkwell_model::ModelWeights;
    use inkwell_pager::{ExpertLayout, Pager};

    let m = ModelWeights::from_gguf(g)
        .map_err(|e| format!("failed to load model weights: {e}"))?;
    // A config claiming zero experts would divide by zero here, and one claiming
    // more layers than the file has would index past `bytes_per_expert`.
    let n_expert = cfg.n_expert.max(1) as usize;
    let bytes_per_expert: Vec<usize> = m
        .layers
        .iter()
        .map(|l| {
            let expert_bytes: usize = l
                .tensors
                .iter()
                .zip(&l.names)
                .filter(|(_, n)| n.contains("exps"))
                .map(|(t, _)| t.nbytes as usize)
                .sum();
            expert_bytes / n_expert
        })
        .collect();
    let n_layer = cfg.n_layer.min(bytes_per_expert.len() as u32);
    let loop_start = cfg.loop_start.min(n_layer);
    let loop_end = cfg.loop_end.min(n_layer);
    let layout = ExpertLayout {
        bytes_per_expert: bytes_per_expert.clone(),
        n_expert,
        n_expert_used: cfg.n_expert_used as usize,
    };
    let slot_kb = layout.slot_bytes() / 1024;
    let per_token: usize = (0..loop_start)
        .chain((0..cfg.n_loop).flat_map(|_| loop_start..loop_end))
        .chain(loop_end..n_layer)
        .map(|l| bytes_per_expert[l as usize] * cfg.n_expert_used as usize)
        .sum();
    println!(
        "expert size/layer: min {} KiB, max {} KiB | expert reads/token (44 visits x8): {} MiB",
        bytes_per_expert.iter().min().copied().unwrap_or(0) / 1024,
        slot_kb,
        per_token / 1_048_576
    );

    // cheap deterministic "rng"
    let mut seed = 0x243f_6a88_85a3_08d3_u64;
    let mut rng = move || xorshift64(&mut seed);

    println!(
        "{:>10} {:>8} {:>10} {:>12} {:>12}",
        "cache MiB", "slots", "hit %", "stream MB/tok", "t/s ceiling"
    );
    for cache_mib in [256usize, 512, 1024, 2048, 3850] {
        let mut p = Pager::new(layout.clone(), n_layer as usize, cache_mib * 1_048_576);
        let mut prev: Vec<Vec<u32>> = vec![Vec::new(); n_layer as usize];
        let mut streamed = 0u64;
        let mut order: Vec<u32> = (0..loop_start).collect();
        for _ in 0..cfg.n_loop {
            order.extend(loop_start..loop_end);
        }
        order.extend(loop_end..n_layer);
        for _ in 0..N_TOK {
            for &l in &order {
                let l = l as usize;
                let mut sel = Vec::with_capacity(8);
                for k in 0..8u32 {
                    let keep = k < prev[l].len() as u32 && rng() % 100 < RHO;
                    sel.push(if keep {
                        prev[l][k as usize]
                    } else {
                        // Uniform over the experts the config actually declares.
                        (rng() % n_expert as u64) as u32
                    });
                }
                // draft-window prefetch: predict with prev_sel, 4 MiB budget
                let mut budget = 4 * 1_048_576usize;
                p.prefetch(l as u32, &prev[l], &mut budget);
                let pre_fills = p.fills_len();
                let _slots = p.resolve(l as u32, &sel);
                let fills = p.take_fills();
                for (fl, _, _) in &fills[pre_fills.min(fills.len())..] {
                    streamed += layout.bytes_per_expert[*fl as usize] as u64;
                }
                prev[l] = sel;
            }
        }
        let (hits, misses) = (p.hits as f64, p.misses as f64);
        let hit_rate = if hits + misses > 0.0 {
            hits / (hits + misses) * 100.0
        } else {
            0.0
        };
        let mb_tok = streamed as f64 / N_TOK as f64 / 1_048_576.0;
        let ceiling = if mb_tok > 0.0 {
            10_000.0 / mb_tok
        } else {
            f64::INFINITY
        };
        println!(
            "{:>10} {:>8} {:>10.1} {:>12.2} {:>12.1}",
            cache_mib,
            p.n_slots(),
            hit_rate,
            mb_tok,
            ceiling
        );
    }
    Ok(())
}

fn sample_bench(cfg: &InklingConfig) {
    use inkwell_sampler::{Rng, Sampler};
    use std::time::Instant;
    let nv = cfg.vocab as usize;
    let logits: Vec<f32> = (0..nv)
        .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 1000.0)
        .collect();
    let mut rng = Rng::new(42);
    let smp = Sampler {
        top_k: 40,
        top_p: 0.95,
        min_p: 0.05,
        temperature: 0.8,
    };
    // warmup
    let mut acc = 0u64;
    for _ in 0..1000 {
        acc += u64::from(smp.sample(&logits, &mut rng));
    }
    let t = Instant::now();
    let iters = 10_000;
    for _ in 0..iters {
        acc += u64::from(smp.sample(&logits, &mut rng));
    }
    let d = t.elapsed();
    println!(
        "sample(topk40,topp.95,minp.05,temp.8) x{} over {} vocab: {:?}/sample ({:.0}/s) [{}]",
        iters,
        nv,
        d / u32::try_from(iters).unwrap_or(1),
        f64::from(iters) / d.as_secs_f64(),
        acc % 97
    );
    let g = Sampler {
        temperature: 0.0,
        ..Sampler::default()
    };
    let t = Instant::now();
    for _ in 0..iters {
        acc += u64::from(g.sample(&logits, &mut rng));
    }
    println!(
        "greedy x{}: {:?}/sample [{acc}]",
        iters,
        t.elapsed() / u32::try_from(iters).unwrap_or(1)
    );
}

fn dump_graph(cfg: &InklingConfig) {
    let sched = inkwell_graph::build_schedule(cfg);
    let mut hist: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut total = 0usize;
    for v in &sched.visits {
        for op in &v.ops {
            *hist.entry(op_name(op)).or_default() += 1;
            total += 1;
        }
    }
    println!("visits: {} | ops total: {}", sched.visits.len(), total);
    let mut h: Vec<_> = hist.into_iter().collect();
    h.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    for (n, c) in h {
        println!("  {n:>14}: {c}");
    }
    println!(
        "per-visit ops: min {} max {}",
        sched.visits.iter().map(|v| v.ops.len()).min().unwrap_or(0),
        sched.visits.iter().map(|v| v.ops.len()).max().unwrap_or(0)
    );
}

fn op_name(op: &inkwell_graph::Op) -> &'static str {
    use inkwell_graph::Op::{
        Attn, Clip, DepthMix, Embed, GateMul, Head, LoopControl, LoopMessage, MoeExperts, MoeRoute,
        Norm, Proj, PushBlock, RelBiasTable, Residual, ShortConv, TauScale, VNorm,
    };
    match op {
        Embed => "embed",
        LoopControl { .. } => "loop_ctrl",
        DepthMix { .. } => "depth_mix",
        Norm { .. } => "norm",
        VNorm => "vnorm",
        Proj { .. } => "proj",
        Clip { .. } => "clip",
        ShortConv { .. } => "shortconv",
        TauScale => "tau",
        RelBiasTable => "rel_bias",
        Attn { .. } => "attn",
        GateMul { .. } => "gate",
        PushBlock => "push_blk",
        Residual => "residual",
        MoeRoute => "moe_route",
        MoeExperts => "moe_exps",
        LoopMessage => "loop_msg",
        Head => "head",
    }
}

/// Append a little-endian `u32` to a diagnostic dump file.
fn dump_u32(f: &mut std::fs::File, v: u32) -> Result<(), String> {
    use std::io::Write as _;
    f.write_all(&v.to_le_bytes())
        .map_err(|e| format!("failed to write dump file: {e}"))
}

/// Append a little-endian `f32` to a diagnostic dump file.
fn dump_f32(f: &mut std::fs::File, v: f32) -> Result<(), String> {
    use std::io::Write as _;
    f.write_all(&v.to_le_bytes())
        .map_err(|e| format!("failed to write dump file: {e}"))
}

/// Read a file of little-endian `u32` token ids.
fn read_ids_file(path: &std::ffi::OsStr) -> Result<Vec<u32>, String> {
    let shown = std::path::Path::new(path).display();
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {shown}: {e}"))?;
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "{shown} is {} bytes, not a multiple of 4; expected little-endian u32 token ids",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
        .collect())
}

/// End-to-end decode: encode prompt tokens one at a time, then generate.
///
/// Returns `Err` for a prompt that cannot be loaded (unreadable ids file, empty
/// prompt) so the process exits non-zero instead of reporting a clean run that
/// generated nothing.
fn run_e2e(gg: &GgufFile, cfg: &InklingConfig, path: &str) -> Result<(), String> {
    use inkwell_run::runner::Runner;
    use std::time::Instant;
    let max_ctx: i64 = std::env::var("INKWELL_MAX_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8192);
    let mut r = if std::path::Path::new(path).is_dir() {
        let repo = {
            let _g = inkwell_run::prof::guard("strepo_open");
            Box::leak(Box::new(
                inkwell_st::StRepo::open(std::path::Path::new(path))
                    .map_err(|e| format!("failed to open safetensors repo {path}: {e}"))?,
            ))
        };
        inkwell_run::prof::mark("strepo_done");
        Runner::load_st(repo, cfg, max_ctx)
    } else {
        Runner::load(gg, cfg, max_ctx)
    };
    eprintln!("runner loaded");
    // real prompt via our tokenizer (bit-identical to llama.cpp)
    let ids = if let Ok(path) = std::env::var("INKWELL_PROMPT_IDS") {
        read_ids_file(std::ffi::OsStr::new(&path))?
    } else {
        {
            let _g = inkwell_run::prof::guard("tokenizer");
            Tokenizer::from_gguf(gg)
                .map_err(|e| format!("failed to load tokenizer: {e}"))?
                .encode(
                    &std::env::var("INKWELL_PROMPT")
                        .unwrap_or_else(|_| "The capital of France is".into()),
                )
        }
    };
    if ids.is_empty() {
        return Err(
            "prompt is empty: set INKWELL_PROMPT, INKWELL_PROMPT_IDS, or pass a tokenizer model"
                .to_owned(),
        );
    }
    // upstream adds no BOS for this model (add_bos=false)
    let t0 = Instant::now();
    let mut pos = 0i64;
    let mut logits = Vec::new();
    if let Some(state) = std::env::var_os("INKWELL_STATE_LOAD") {
        r.load_state(&state.to_string_lossy());
        pos = ids.len() as i64 - 1;
        eprintln!("state loaded; skipped encode of {} tok", ids.len() - 1);
    } else {
        let prompt = &ids[..ids.len() - 1];
        let prefill_min = std::env::var("INKWELL_PREFILL_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let use_prefill =
            prompt.len() >= prefill_min && std::env::var_os("INKWELL_NO_PREFILL").is_none();
        if use_prefill {
            let _ = r.prefill_chunked(prompt, 0);
            pos = prompt.len() as i64;
        } else {
            for &id in prompt {
                // Prompt rows before the final row never need logits, so run only
                // the state-update graph and omit lm_head/logits entirely.
                r.step_prompt_state(id, pos);
                pos += 1;
            }
            eprintln!("prompt lm_head/logits skipped for non-final encode rows");
        }
        eprintln!(
            "encode {} tok in {:?} ({})",
            prompt.len(),
            t0.elapsed(),
            if use_prefill { "chunked" } else { "serial" }
        );
        r.clear_step_cache();
    }
    if let Some(state) = std::env::var_os("INKWELL_STATE_SAVE") {
        r.save_state(&state.to_string_lossy());
        eprintln!("state saved");
    }
    // last prompt token → first generated
    let mut t1 = Instant::now();
    let mut id = ids[ids.len() - 1];
    let mut gen_ids = Vec::new();
    let n_gen: usize = std::env::var("INKWELL_GENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    // INKWELL_FORCE_IDS=<u32le file>: teacher-force this generated-token sequence.
    // Row 0 is produced from the final prompt token; force[0] is then fed at row 1.
    let force_ids = match std::env::var_os("INKWELL_FORCE_IDS") {
        Some(path) => Some(read_ids_file(&path)?),
        None => None,
    };
    if let Some(f) = &force_ids {
        if f.len() < n_gen {
            return Err(format!(
                "INKWELL_FORCE_IDS has {} tokens, need {n_gen}",
                f.len()
            ));
        }
    }
    // INKWELL_VTEST8: after every serial step, replay the 8 tokens just
    // processed as one step_block (conv state snapshotted 8 steps back) and
    // compare all 8 rows against the serial logits — covers deep rows, which
    // the single-row VTEST cannot reach.
    let vtest8 = std::env::var_os("INKWELL_VTEST8").is_some();
    let mut fed: Vec<u32> = Vec::new();
    let mut hist_logits: std::collections::VecDeque<Vec<f32>> =
        std::collections::VecDeque::new();
    let mut hist_snaps: std::collections::VecDeque<Vec<Vec<f32>>> =
        std::collections::VecDeque::new();
    let (mut vt8_rows, mut vt8_bad) = (0usize, 0usize);
    // INKWELL_STEPDBG: per-token stepwall/gen/top5/poststep prints (they cost
    // ~0.5ms of unbuffered stderr + scans on the token boundary); default off.
    let stepdbg = std::env::var_os("INKWELL_STEPDBG").is_some() || vtest8;
    let mut logit_dump = std::env::var_os("INKWELL_LOGIT_DUMP")
        .map(|path| {
            std::fs::File::create(&path)
                .map_err(|e| format!("failed to create logit dump {}: {e}", path.to_string_lossy()))
        })
        .transpose()?;
    // Optional cache-warming generation rows: they execute normally but are
    // excluded from the final decode timing. This matters for state-reload
    // benchmarks because snapshots do not serialize expert-cache contents.
    let warm_gen: usize = std::env::var("INKWELL_WARM_GENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
        .min(n_gen);
    let dump_logits = logit_dump.is_some();
    // INKWELL_BTEST8: run one 8-token block at the current position and dump
    // its rows. Inputs are the final prompt token followed by force[0..7].
    if std::env::var_os("INKWELL_BTEST8").is_some() {
        let Some(f) = force_ids.as_ref() else {
            return Err("INKWELL_BTEST8 needs INKWELL_FORCE_IDS".to_owned());
        };
        if f.len() < 7 {
            return Err(format!(
                "INKWELL_BTEST8 needs at least 7 forced ids, got {}",
                f.len()
            ));
        }
        let mut blk = [0u32; 8];
        blk[0] = id;
        blk[1..].copy_from_slice(&f[..7]);
        let vl = r.step_block(&blk, pos);
        let nv = vl.len() / 8;
        if let Some(f) = &mut logit_dump {
            for j in 0..8 {
                dump_u32(f, nv as u32)?;
                for x in &vl[j * nv..(j + 1) * nv] {
                    dump_f32(f, *x)?;
                }
            }
        }
        eprintln!("BTEST8 base={pos} rows=8");
        return Ok(());
    }
    for g in 0..n_gen {
        if g == warm_gen {
            t1 = Instant::now();
        }
        if vtest8 {
            hist_snaps.push_back(r.snapshot_conv());
        }
        let ts = Instant::now();
        let (best, fed_id);
        if stepdbg || dump_logits {
            logits = r.step(id, pos);
            if stepdbg {
                eprintln!("stepwall={:.1}ms", ts.elapsed().as_secs_f64() * 1e3);
            }
            let ta = Instant::now();
            best = argmax(&logits);
            fed_id = id;
            if let Some(f) = &mut logit_dump {
                dump_u32(f, logits.len() as u32)?;
                for x in &logits {
                    dump_f32(f, *x)?;
                }
            }
            if stepdbg {
                if g == 0 {
                    eprintln!(
                        "gen0-logits sum={:.5} first3={:?}",
                        logits.iter().sum::<f32>(),
                        &logits[..logits.len().min(3)]
                    );
                }
                eprintln!("gen {g}: id={id} next={best} top5={:?}", top(&logits, 5));
                eprintln!("poststep={:.1}ms", ta.elapsed().as_secs_f64() * 1e3);
            }
        } else {
            best = r.step_id(id, pos) as usize;
            fed_id = id;
        }
        pos += 1;
        if g == 0 {
            inkwell_run::prof::mark("gen0_step_done");
        }
        id = if let Some(f) = &force_ids {
            f[g]
        } else {
            best as u32
        };
        gen_ids.push(id);
        if vtest8 {
            fed.push(fed_id);
            hist_logits.push_back(logits.clone());
            if hist_snaps.len() > 8 {
                hist_snaps.pop_front();
                hist_logits.pop_front();
            }
            if hist_snaps.len() == 8 {
                // steps g-7..g fed fed[g-7..=g] at pos-8..pos-1
                let mut blk = [0u32; 8];
                blk.copy_from_slice(&fed[g - 7..=g]);
                let base = pos - 8;
                let snap = hist_snaps.front().expect("8 conv snapshots").clone();
                r.restore_conv(&snap);
                let tb = Instant::now();
                let vl = r.step_block(&blk, base);
                let msb = tb.elapsed().as_secs_f64() * 1e3;
                let nv = logits.len();
                let mut line = String::new();
                for j in 0..8 {
                    let row = &vl[j * nv..(j + 1) * nv];
                    let ser = &hist_logits[j];
                    let d: f32 = row
                        .iter()
                        .zip(ser.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    let ba = argmax(row);
                    let sa = argmax(ser);
                    // serial top1-top2 margin: a flip inside it is fp noise
                    let t2 = top(ser, 2);
                    let margin = if t2.len() >= 2 {
                        t2[0].1 - t2[1].1
                    } else {
                        f32::INFINITY
                    };
                    vt8_rows += 1;
                    if ba != sa {
                        vt8_bad += 1;
                        eprintln!("VTEST8 MISMATCH g={g} base={base} j={j} block={ba} serial={sa} serial_margin={margin:.4} maxd={d:.5}");
                    }
                    {
                        use std::fmt::Write as _;
                        let _ = write!(
                            line,
                            " j{j}:{} d={d:.1e}",
                            if ba == sa { "ok" } else { "BAD" }
                        );
                    }
                }
                eprintln!("VTEST8 g={g} base={base} blk={msb:.0}ms{line}");
            }
        }
    }
    if vtest8 {
        eprintln!("VTEST8 total: rows={vt8_rows} mismatches={vt8_bad}");
    }
    let dec_t = t1.elapsed();
    if let Some(path) = std::env::var_os("INKWELL_GEN_IDS_DUMP") {
        let mut f = std::fs::File::create(&path).map_err(|e| {
            format!(
                "failed to create generated ids dump {}: {e}",
                path.to_string_lossy()
            )
        })?;
        for id in &gen_ids {
            dump_u32(&mut f, *id)?;
        }
    }
    let text = Tokenizer::from_gguf(gg)
        .map_err(|e| format!("failed to load tokenizer: {e}"))?
        .decode(&gen_ids)
        .unwrap_or_else(|_| "<decode error>".into());
    eprintln!("generated text: {text:?}");
    eprintln!("decode 8 tok in {dec_t:?}");
    if warm_gen > 0 {
        eprintln!(
            "decode_timed {} tok in {:.6}s",
            n_gen - warm_gen,
            dec_t.as_secs_f64()
        );
    }
    inkwell_run::runner::stepprof_dump();

    if std::env::var_os("INKWELL_VTEST").is_some() {
        // verify path sanity: block of 8×(last id) at `pos` — row 0 logits must
        // equal what step() produced for that id at pos.
        // correct baseline: step() for `id` AT `pos` (not the stale decode
        // logits). Conv state is snapshotted + restored around it so the block
        // sees the same conv position; KV at pos is rewritten with identical
        // values by the block's token 0.
        let snap = r.snapshot_conv();
        let logits0 = r.step(id, pos);
        r.restore_conv(&snap);
        let blk = [id; 8];
        let t2 = Instant::now();
        let vl = r.step_block(&blk, pos);
        eprintln!("verify-8 in {:?}", t2.elapsed());
        let nv = logits0.len();
        let d: f32 = vl[..nv]
            .iter()
            .zip(logits0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let b0 = argmax(&vl[..nv]);
        let br = argmax(&logits0);
        eprintln!("verify row0: max|d|={d:.6} argmax={b0} vs step argmax={br}");
        // also dump row7-vs-row0 sanity: rows should diverge (different KV)
    }

    if std::env::var("INKWELL_SPEC").as_deref() == Ok("mtp") {
        return run_spec_mtp(&mut r, gg, &ids, &gen_ids, id, pos, path, max_ctx);
    }
    if let Ok(spec) = std::env::var("INKWELL_SPEC") {
        run_spec_ngram(&mut r, gg, &ids, &gen_ids, id, pos, &spec)?;
    }
    Ok(())
}

/// `INKWELL_SPEC=mtp`: `DSpark` draft cycles over `step_block`.
fn run_spec_mtp(
    r: &mut inkwell_run::runner::Runner,
    gg: &GgufFile,
    ids: &[u32],
    gen_ids: &[u32],
    mut id: u32,
    mpos: i64,
    path: &str,
    max_ctx: i64,
) -> Result<(), String> {
    let pos = mpos;
    // DSpark draft: bootstrap feats via a throwaway block on `id` at pos,
    // then cycles of step_block(vtok) -> accept -> ctx_append -> propose.
    let blk0 = [id; 8];
    let _ = r.step_block(&blk0, pos); // creates block_feats
    r.rollback_conv(1);
    let Some(unembed) = r.unembed_desc() else {
        return Err("the loaded runner exposes no unembed descriptor for the MTP draft".to_owned());
    };
    let mut mtp = inkwell_run::draft::Mtp::new(
        path,
        unembed,
        r.block_feats_ptr(),
        max_ctx as usize,
    );
    // Prompt ctx: replay the prompt through step_block in NB-sized chunks so
    // draft ctx-K/V covers positions 0..pos (reference does this in prefill).
    {
        let t0p = std::time::Instant::now();
        // tokens for every committed position so far: prompt + serial gen
        let toks: Vec<u32> = ids.iter().copied().chain(gen_ids.iter().copied()).collect();
        let mut bases: Vec<i64> = Vec::new();
        let mut b: i64 = 0;
        let last_full = (toks.len() as i64) - 8; // need 8 real tokens per block
        while b <= last_full {
            bases.push(b);
            b += 8;
        }
        if let Some(&last) = bases.last() {
            if last != last_full {
                bases.push(last_full); // final overlapping chunk ends at pos-1
            }
        }
        bases.dedup();
        for &bc in &bases {
            if bc < 0 {
                continue;
            }
            let mut blk = [0u32; 8];
            for j in 0..8 {
                blk[j] = toks[(bc as usize) + j];
            }
            eprintln!("ctx replay base={bc}");
            let _ = r.step_block(&blk, bc);
            inkwell_run::draft::dev_sync();
            eprintln!("  block done");
            mtp.ctx_append(bc);
            inkwell_run::draft::dev_sync();
            eprintln!("  ctx appended (sync ok)");
        }
        eprintln!(
            "prompt ctx replay: {} blocks in {:?}",
            bases.len(),
            t0p.elapsed()
        );
    }
    // blk0 again: feats slab must hold rows for pos..pos+7 (replay overwrote it)
    let _ = r.step_block(&blk0, pos);
    r.rollback_conv(1);
    mtp.ctx_append(pos);
    // the anchor sits at `pos`: the verify block is [anchor, d1..d7] at
    // pos..pos+7 (same frame as VTEST / Mtp::cycle), not pos+1 — a +1 base
    // processes the anchor twice ("capital of of ...").
    let mut c = pos;
    let mut kp = 8usize;
    let mut vtok = mtp.propose(c, id, 0, &mut kp);
    let target: usize = std::env::var("INKWELL_SPEC_GENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let mut spec_ids: Vec<u32> = Vec::new();
    let (mut rounds, mut accepted) = (0u64, 0u64);
    let mut spec_rng: u64 = 0x243F6A8885A308D3;
    let t2 = std::time::Instant::now();
    while spec_ids.len() < target {
        let tv = std::time::Instant::now();
        inkwell_run::moe::SPEC_NSLOTS.store((kp * 8) as i32, std::sync::atomic::Ordering::Relaxed);
        let vl = r.step_block(&vtok, c);
        let ms = tv.elapsed().as_secs_f64() * 1e3;
        let nv = vl.len() / 8;
        let mut verify = [0u32; 8];
        for j in 0..8 {
            verify[j] = argmax(&vl[j * nv..(j + 1) * nv]) as u32;
        }
        // probabilistic acceptance (vLLM draft_sample_method=probabilistic):
        // accept draft d at row j w.p. min(1, p_target(d)/p_draft(d)); on
        // rejection emit a sample from the residual (p_t - p_d)+.
        let mut n = 0;
        let mut emitted: Vec<u32> = Vec::with_capacity(8);
        if std::env::var_os("INKWELL_SPEC_PROB").is_some() {
            for j in 0..kp - 1 {
                let d = vtok[j + 1] as usize;
                let vrow = &vl[j * nv..(j + 1) * nv];
                let pt = softmax_prob(vrow, d);
                let pd = softmax_prob(&mtp.dz[j + 1], d);
                let u = rng_unit(xorshift64(&mut spec_rng));
                if rounds <= 3 && j < 3 {
                    let t5v = top(vrow, 5);
                    let t5d = top(&mtp.dz[j + 1], 5);
                    eprintln!(
                        "      j{j} d={d} pt={pt:.4} pd={pd:.4} targ_top5={t5v:?} draft_top5={t5d:?}"
                    );
                }
                if u < (pt / pd.max(1e-300)).min(1.0) {
                    n += 1;
                    emitted.push(d as u32);
                } else {
                    emitted.push(residual_sample(vrow, &mtp.dz[j + 1], &mut spec_rng));
                    break;
                }
            }
            if n == kp - 1 {
                emitted.push(verify[kp - 1]);
            }
        } else {
            while n < kp - 1 && vtok[n + 1] == verify[n] {
                n += 1;
            }
            emitted.extend_from_slice(&verify[..=n]);
        }
        let ne = emitted.len();
        spec_ids.extend_from_slice(&emitted);
        id = emitted[emitted.len() - 1];
        rounds += 1;
        accepted += n as u64;
        let c_old = c;
        c += ne as i64;
        eprintln!("spec r{rounds}: verify={ms:.1}ms accept={n} emit={ne} pos={c}");
        eprintln!("   vtok={vtok:?}\n   veri={verify:?}");
        r.rollback_conv(ne);
        let td = std::time::Instant::now();
        mtp.ctx_append(c_old);
        vtok = mtp.propose(c, id, n, &mut kp);
        // fewer distinct tokens -> smaller expert union in verify: pad
        // rows past INKWELL_SPEC_DLEN with the anchor (never emitted).
        let dlen: usize = std::env::var("INKWELL_SPEC_DLEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(7)
            .min(kp - 1);
        for j in dlen + 1..8 {
            vtok[j] = vtok[0];
        }
        eprintln!("          draft={:.1}ms", td.elapsed().as_secs_f64() * 1e3);
    }
    report_spec(gg, &spec_ids, t2.elapsed(), rounds, accepted, rounds.max(1) * 7)
}

/// Print the spec-decode outcome shared by both draft strategies.
///
/// `drafted` is how many draft tokens the rounds proposed (MTP: seven per
/// round), so the acceptance rate means the same thing for both.
fn report_spec(
    gg: &GgufFile,
    spec_ids: &[u32],
    elapsed: std::time::Duration,
    rounds: u64,
    accepted: u64,
    drafted: u64,
) -> Result<(), String> {
    let secs = elapsed.as_secs_f64().max(1e-9);
    let text = Tokenizer::from_gguf(gg)
        .map_err(|e| format!("failed to load tokenizer: {e}"))?
        .decode(spec_ids)
        .unwrap_or_else(|_| "<decode error>".into());
    eprintln!("spec text: {text:?}");
    eprintln!(
        "spec: {} tok in {secs:.1}s = {:.1} tok/s ({rounds} rounds, accept {:.0}%, {:.2} tok/round)",
        spec_ids.len(),
        spec_ids.len() as f64 / secs,
        100.0 * accepted as f64 / drafted.max(1) as f64,
        spec_ids.len() as f64 / rounds.max(1) as f64
    );
    Ok(())
}

/// `INKWELL_SPEC=<k>`: n-gram draft verified through `step_block`.
fn run_spec_ngram(
    r: &mut inkwell_run::runner::Runner,
    gg: &GgufFile,
    ids: &[u32],
    gen_ids: &[u32],
    mut id: u32,
    mut pos: i64,
    spec: &str,
) -> Result<(), String> {
    // spec decode: rounds of [committed id + <=7 drafts] through step_block;
    // accept the matching prefix, emit it + the bonus row, rewind conv.
    let k: usize = spec.parse().unwrap_or(7).min(7);
    let mut drafter = inkwell_spec::NgramDraft::new(4);
    use inkwell_spec::Draft;
    let mut hist: Vec<u32> = ids.to_vec();
    hist.extend_from_slice(gen_ids);
    hist.push(id);
    let target: usize = std::env::var("INKWELL_SPEC_GENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let mut spec_ids: Vec<u32> = Vec::new();
    let (mut rounds, mut drafted, mut accepted) = (0u64, 0u64, 0u64);
    let t2 = std::time::Instant::now();
    while spec_ids.len() < target {
        let draft = drafter.propose(&hist, k);
        let nd = draft.len();
        let mut blk = [id; 8];
        for (i, &d) in draft.iter().enumerate() {
            blk[i + 1] = d;
        }
        let tv = std::time::Instant::now();
        let vl = r.step_block(&blk, pos);
        let ms = tv.elapsed().as_secs_f64() * 1e3;
        let nv = vl.len() / 8;
        let verify: Vec<u32> = (0..8)
            .map(|j| argmax(&vl[j * nv..(j + 1) * nv]) as u32)
            .collect();
        let mut n = 0;
        while n < nd && draft[n] == verify[n] {
            n += 1;
        }
        let mut emitted: Vec<u32> = draft[..n].to_vec();
        emitted.push(verify[n]);
        let ne = emitted.len();
        hist.extend_from_slice(&emitted);
        spec_ids.extend_from_slice(&emitted);
        // `emitted` always holds at least `verify[n]`.
        if let Some(&last) = emitted.last() {
            id = last;
        }
        pos += ne as i64;
        rounds += 1;
        drafted += nd as u64;
        accepted += n as u64;
        eprintln!("spec r{rounds}: verify={ms:.1}ms draft={nd} accept={n} emit={ne} pos={pos}");
        r.rollback_conv(ne);
    }
    report_spec(gg, &spec_ids, t2.elapsed(), rounds, accepted, drafted)
}

/// Index of the largest logit. `total_cmp` keeps NaN ordering deterministic,
/// and an empty slice yields 0 so a malformed row cannot panic the harness.
fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

/// One xorshift64 step: the harness's deterministic pseudo-randomness.
fn xorshift64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Uniform `[0, 1)` from the top 53 bits of a xorshift64 word.
fn rng_unit(word: u64) -> f64 {
    (word >> 11) as f64 / ((1u64 << 53) as f64)
}

fn top(l: &[f32], n: usize) -> Vec<(usize, f32)> {
    // A zero-length request must not index v[n - 1] below.
    if n == 0 || l.is_empty() {
        return Vec::new();
    }
    // linear top-k: keep a sorted best-n, no big allocations
    let mut v: Vec<(usize, f32)> = Vec::with_capacity(n + 1);
    for (i, &x) in l.iter().enumerate() {
        if v.len() < n || x > v[n - 1].1 {
            v.push((i, x));
            let mut j = v.len() - 1;
            while j > 0 && v[j].1 > v[j - 1].1 {
                v.swap(j, j - 1);
                j -= 1;
            }
            v.truncate(n);
        }
    }
    v
}

fn softmax_prob(l: &[f32], d: usize) -> f64 {
    let m = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let (mut s_, mut pd) = (0.0f64, 0.0f64);
    for (i, &v) in l.iter().enumerate() {
        let e = ((v - m) as f64).exp();
        s_ += e;
        if i == d {
            pd = e;
        }
    }
    pd / s_.max(1e-300)
}

fn residual_sample(vrow: &[f32], drow: &[f32], rng: &mut u64) -> u32 {
    let mv = vrow.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let md = drow.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut res = vec![0f64; vrow.len()];
    let (mut sv, mut sd) = (0.0f64, 0.0f64);
    for i in 0..vrow.len() {
        sv += ((vrow[i] - mv) as f64).exp();
        sd += ((drow[i] - md) as f64).exp();
    }
    let mut z = 0.0f64;
    for i in 0..vrow.len() {
        let r = (((vrow[i] - mv) as f64).exp() / sv - ((drow[i] - md) as f64).exp() / sd).max(0.0);
        res[i] = r;
        z += r;
    }
    if z <= 0.0 {
        return argmax(vrow) as u32;
    }
    let mut u = rng_unit(xorshift64(rng)) * z;
    for (i, &r) in res.iter().enumerate() {
        u -= r;
        if u <= 0.0 {
            return i as u32;
        }
    }
    vrow.len().saturating_sub(1) as u32
}

#[cfg(test)]
mod tests {
    use super::{argmax, parse_mode, read_ids_file, rng_unit, top, xorshift64, Mode, MODE_LIST};
    use crate::test_support::TempDir;

    fn argv(list: &[&str]) -> std::vec::IntoIter<String> {
        list.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>().into_iter()
    }

    #[test]
    fn unknown_mode_is_a_usage_error_that_lists_the_valid_modes() {
        // The mode is validated before the model is opened, so a typo costs
        // nothing and exits 2 rather than after a multi-GB mmap.
        let missing = TempDir::new("no-model");
        let path = missing.join("does-not-exist.gguf");
        let err = parse_mode(Some("--nope".to_owned()), &mut argv(&[]), &path.to_string_lossy())
            .expect_err("unknown mode");
        assert_eq!(err.exit_code(), 2);
        let msg = err.to_string();
        assert!(msg.contains("unknown mode for"), "got: {msg}");
        assert!(msg.contains("--nope"), "got: {msg}");
        assert!(msg.contains(MODE_LIST), "got: {msg}");
    }

    #[test]
    fn mode_value_arguments_are_required_up_front() {
        let path = "/models/m.gguf";
        for (list, flag) in [
            (vec!["--tok"], "--tok"),
            (vec!["--encode-file"], "--encode-file"),
            (vec!["--encode-file", "in.txt"], "--encode-file"),
            (vec!["--decode-file"], "--decode-file"),
            (vec!["--decode-file", "in.ids"], "--decode-file"),
        ] {
            let mut it = argv(&list);
            let mode = it.next();
            let err = parse_mode(mode, &mut it, path).expect_err("missing value");
            assert_eq!(err.exit_code(), 2, "{list:?}");
            assert!(err.to_string().starts_with(flag), "got: {err}");
        }
    }

    #[test]
    fn modes_parse_without_touching_the_filesystem() {
        let path = "/models/m.gguf";
        let mut it = argv(&["--run"]);
        assert!(matches!(
            parse_mode(it.next(), &mut it, path).expect("--run parses"),
            Mode::Run
        ));
        let mut it = argv(&["--tok", "hello world"]);
        match parse_mode(it.next(), &mut it, path).expect("--tok parses") {
            Mode::Tok(text) => assert_eq!(text, "hello world"),
            _ => panic!("--tok must parse to Mode::Tok"),
        }
        let mut it = argv(&["--encode-file", "in.txt", "out.ids"]);
        match parse_mode(it.next(), &mut it, path).expect("--encode-file parses") {
            Mode::EncodeFile { input, output } => {
                assert_eq!((input.as_str(), output.as_str()), ("in.txt", "out.ids"));
            }
            _ => panic!("--encode-file must parse to Mode::EncodeFile"),
        }
        let mut it = argv(&[]);
        assert!(
            matches!(parse_mode(None, &mut it, path).expect("no mode"), Mode::Summary),
            "a bare model path prints the summary"
        );
    }

    #[test]
    fn argmax_handles_empty_and_hostile_rows() {
        assert_eq!(argmax(&[]), 0, "an empty row must not panic");
        assert_eq!(argmax(&[0.1, 0.9, 0.2]), 1);
        assert_eq!(argmax(&[-3.0, -1.0, -2.0]), 1);
        assert_eq!(
            argmax(&[f32::NAN, 1.0, 0.5]),
            0,
            "total_cmp orders NaN above finite values"
        );
    }

    #[test]
    fn top_with_zero_or_an_empty_row_returns_nothing() {
        // The old code indexed v[n - 1] and panicked for n == 0.
        assert!(top(&[1.0, 2.0], 0).is_empty(), "top(l, 0) must be empty");
        assert!(top(&[], 3).is_empty(), "top of an empty row must be empty");
        assert_eq!(top(&[0.5, 0.9, 0.1], 2), [(1, 0.9), (0, 0.5)]);
    }

    #[test]
    fn read_ids_file_rejects_torn_words() {
        let dir = TempDir::new("ids");

        let good = dir.join("good.ids");
        std::fs::write(&good, [1u32.to_le_bytes(), 2u32.to_le_bytes()].concat()).expect("write ids");
        assert_eq!(read_ids_file(good.as_os_str()).expect("read ids"), [1, 2]);

        let torn = dir.join("torn.ids");
        std::fs::write(&torn, [0u8; 7]).expect("write torn ids");
        let err = read_ids_file(torn.as_os_str()).expect_err("7 bytes is not u32 ids");
        assert!(err.contains("multiple of 4"), "got: {err}");

        assert!(
            read_ids_file(dir.join("missing.ids").as_os_str()).is_err(),
            "a missing file must be an error, not a panic"
        );
    }

    #[test]
    fn xorshift_rng_is_deterministic_and_unit_bounded() {
        let mut a = 42u64;
        let mut b = 42u64;
        assert_eq!(xorshift64(&mut a), xorshift64(&mut b));
        assert_ne!(a, 0, "xorshift must never collapse to a zero state");

        assert!(rng_unit(0) >= 0.0);
        assert!(rng_unit(0) < 1.0);
        assert!(rng_unit(u64::MAX) < 1.0, "top 53 bits stay below 1.0");
        assert!((0.0..1.0).contains(&rng_unit(0x243f_6a88_85a3_08d3)));
    }
}
