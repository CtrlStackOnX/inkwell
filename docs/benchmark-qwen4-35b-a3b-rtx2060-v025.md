# Qwen4-35B-A3B on RTX 2060 (Inkwell v0.2.5)

Tested 2026-12-24 to 2026-12-25 on the sidecar (`nonya-helper`), as a fresh re-test of the latest Inkwell release. Same suite as the v0.2.0 test: context ladder 512–64K, dedicated 128K arm, functional battery, release-workload replicas, and resource monitoring.

## Headline

- The v0.2.5 release binary generates natively on the RTX 2060 (sm_75) — issue #29 fixed.
- Decode **+126–208%** at every rung vs v0.2.0 (same box, same model, same harness).
- At like-for-like shape, the RTX 2060 beats the published GTX 1060 numbers on both prefill and decode.

## Machine

- RTX 2060 6 GB (sm_75), Pentium G3258 (no AVX2), 24 GB RAM, Ubuntu 26.04, CUDA 12 runtime (bundled + system 12.4)
- Inkwell v0.2.5 (release binary, Rust + CUDA, EXL3)
- Model: Qwen4-35B-A3B (v3-12GB / v2-12GB — verified the same checkpoint: identical index SHA `6fec6bec…19643`, byte-identical shard sizes)

## Context ladder A/B

Method: effort=0, warmup 1 + passes 2, `ssd_reads=0`, `mtp=4` throughout. v0.2.0 controls re-run in the same session reproduce the record at 4096 (466.6/22.3 vs record 467.0/23.3) and 65536 (426.9/22.3 vs 428.0/20.1), so the A/B is valid against today's machine state.

| ctx | v0.2.5 prefill / decode | v0.2.0 prefill / decode | decode Δ |
|---|---|---|---|
| 512 | 319.1 / 64.2 | 237.6 / 28.4 | +126% |
| 1024 | 453.7 / 78.6 | 288.2 / 28.2 | +179% |
| 2048 | 538.2 / 83.2 | 335.9 / 28.4 | +193% |
| 4096 | 549.1 / 71.8 | 467.0 / 23.3 | +208% |
| 8192 | 529.8 / 64.2 | 474.5 / 23.4 | +174% |
| 12288 | 523.5 / 65.4 | 475.8 / 23.5 | +178% |
| 16384 | 518.4 / 55.2 | 473.7 / 23.2 | +138% |
| 24576 | 493.7 / 64.7 | 433.3 / 22.8 | +184% |
| 32768 | 478.4 / 62.4 | 387.9 / 23.0 | +171% |
| 49152 | 451.1 / 62.9 | 404.6 / 23.0 | +173% |
| 65536 | 432.8 / 56.6 | 428.0 / 20.1 | +182% |

11/11 rungs rc=0. The 64K decode bottleneck from v0.2.0 (20.1 tok/s) is broken — PR #35/#36 landed, and they translate to sm_75 despite being Pascal-targeted.

## Published-shape comparison

Same weights (V2==V3 verified), developer's exact shape + verbatim sampling flags (`--effort none --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.05 --seed 42 --max-tokens 256`, `--profile dedicated`):

| Row | This box (RTX 2060) | Published (GTX 1060) | Δ |
|---|---|---|---|
| 4K dedicated | **418.8 prefill / 70.5 decode** | 324.6 / 46.0 | **+29% / +53%** |
| 64K dedicated | **440.0 prefill / 57.4 decode** | 261.6 / 33.4 | **+68% / +72%** |

The v0.2.0 machine-shape penalty (2060 below the published numbers) is fully gone.

## Functional

- Tool battery **11/12**: C3 parallel calls now PASS (2 calls; v0.2.0 returned 1). B3 object-form `tool_choice` still FAILS (`unsupported tool_choice: {...}; supported values are "auto", "none", "required"`).
- Serve probes 6/6; reasoning OK (the `"$50"` phrasing makes the model reason from `"$0.00"` — rephrased without `$`, correct).
- `--require-ram` PASS; `/tokenize` HTTP 200 in 0.0035s with correct token ids.
- Arm C replicas: decode-turn cold 44.12 / warm 55.25 tok/s (v0.2.0: 31.91/36.14); prefill-turn 682.53 tok/s (v0.2.0: 548.68).

## 128K dedicated arm

- Serve boots at ctx 131072 (~60s), `served as: Qwen4-35B-A3B (v3-12GB)`; calibrate ratio 1.164 (identical to v0.2.0).
- **deep-15: PASS** — `ZULU-7734` retrieved at 114,580 prompt tokens, [335.8s] (v0.2.0: 403.3s).
- **deep-60: PASS** — `MIKE-4821` at 114,578 tokens, [335.3s].
- **deep-75: retrieval works, format degraded** — answered `9163` (correct number at 75% depth) but dropped the `BRAVO-` prefix; v0.2.0 returned the full `BRAVO-9163` on identical weights and prompt shape. Recorded as a finding, not a functional failure.
- **decodelen: PASS** — forced full-length decode completes: finish_reason=length, 768 completion tokens, [351.9s].

## Resources

- Swap: **0 MB max across the entire run** (2552 monitor samples, 01:31–02:57 UTC, incl. ladder + 128K + all serves). Caveat: the leak was demonstrated at 16 GB RAM; this box has 24 GB.
- GPU peak 5320/5739 MiB — the 6 GB card is the binding constraint.
- RAM min available 13051 MB.

## Caveats

1. No CPU fallback (CUDA error 100 with `CUDA_VISIBLE_DEVICES=` empty) — carried from v0.2.0.
2. B3 object-form `tool_choice` still 400 (supported: auto/none/required).
3. #29 mechanism undocumented — static surface sm_61-only (24 cubins, no PTX), `~/.local/share/inkwell/staging/` empty, no runtime-compile artifacts in /tmp; the empirical gate (generation on sm_75) stands.
4. Updater prunes prior releases (v0.1.5 pruned on v0.2.5 install; keeps new + previous only).
5. Bench default effort changed to 0.7 in v0.2.5 ("natural completion"); pin `--effort 0` for A/B comparisons.
6. deep-75 format nuance above.

## Provenance

- Run log: `wiki/personal/Projects/AI Sidecar/Inkwell v0.2.5 Qwen4 Test Run Log 2026-12-24.md` (COMPLETE)
- Dev report #6: `wiki/personal/Projects/AI Sidecar/Inkwell v0.2.5 Qwen4 RTX 2060 Dev Report 2026-12-24.md` (COMPLETE)
- X findings working copy: `projects/x-brand-grok/notes/findings-20261224-inkwell-v025.md`
- Artifacts: `projects/ai-sidecar/inkwell-v025/` (all box logs); box logs at `/mnt/data1/logs/inkwell-v025/`
