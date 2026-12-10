# Inkwell

**Inkwell** is a standalone Rust + CUDA inference engine for **Inkling-2** MoE models in **EXL3 (Trellis + Hadamard)** and GGUF formats, engineered from scratch to run fast on consumer GPUs without Tensor Cores (including NVIDIA Pascal / GTX 1060 6 GB).

## Highlights (v0.1.2)

- **Custom EXL3 CUDA kernels** (`crates/inkwell-cuda`):
  - Exact-track dense and 8-wide MoE GEMV kernels with fail-closed Pascal SASS NOP-stripping (`ch2nopless`), `ch2_mul16_lo` PRMT pairing, batched dense attention projections (`gemv_batchf`), fused attention gate/sink/relbias (`decode_fuse.cuh`), and vectorized Hadamard (`HADVEC`).
  - Adaptive chunked prefill engine (`chunk=1024` default, threshold 24 tokens in chat/serve) with dynamic arena allocation, active-expert H2D coalescing, cache-scratch overlap, and automatic per-architecture GEMM dispatch (`gpu_caps.cuh`):
    - **Turing / Ampere / Ada / Hopper (`sm_75+` with Tensor Cores)**: INT8 Tensor Core `IMMA` dense and grouped MoE GEMMs (`prefill_tc_i8.cuh`, `mma.sync.aligned.m16n8k32` on `sm_80+` and `4× m8n8k16` on `sm_75`; override with `INKWELL_PF_TC=0|1`).
    - **Pascal GP102/104/106 (`sm_61`) & non-TC Turing**: centered INT8 `dp4a` dense and grouped MoE GEMMs (`358.5 tok/s` @ 512, `354.5 tok/s` @ 4K on GTX 1060 6 GB).
    - **Tesla P100 (`sm_60`)**: native `half2`/`__hfma2` FP16 EXL3 prefill kernels (`prefill_fp16.cuh`, `INKWELL_PF_FP16=0|1`) with software `dp4a` guards (`ink_bytesum_u32()`).
    - **Fallback**: bit-exact FP32 (`INKWELL_PF_INT8=0`).
  - Quantized KV cache (`K8V4` + `INT8`/`FP8`/`K8V6`/`K4V2`) with single-pass GQA3 decode attention (`attn_kvq_gqa3.cuh`) and 16-row paired head-major `K8V4` layout across decode and flash prefill. Auto-defaults keep `F16` up to `8,192` tokens and switch to `K8V4` + `dp4a` above `8,192` tokens.
  - **Dynamic GPU-agnostic VRAM placement**: GPUs `> 6.5 GiB` automatically size resident expert layers and per-layer cache from free VRAM (placing all `24/24` MoE layers on GPU on 12/16/24 GB cards such as Tesla P100 16 GB), while GPUs `<= 6.5 GiB` preserve the exact tuned 6 GB GTX 1060 profile (`10/24` resident layers + DP-tuned `kslot` cache ladder up to `1,264 MiB`).
  - **7-arch CUDA fatbin**: native CUBINs for `sm_60, sm_61, sm_75, sm_80, sm_86, sm_89, sm_90` plus `compute_90` PTX forward compatibility (both `inkwell` and bundled `libggml-cuda.so`).
- **Fast Rust host pipeline**: AVX2-accelerated sampler (up to 8.3× faster at 131K vocab), parallelized BPE tokenizer, and overlapped direct `mmap → pinned` model startup (~21.1 s warm).
- **OpenAI-compatible HTTP/SSE server** (`inkwell serve`): `/health`, `/v1/models`, `/v1/chat/completions` (streaming & non-streaming, `reasoning_effort`, `reasoning_content`), and `/v1/completions`.
- **Interactive terminal chat & one-shot CLI** (`inkwell`, `inkwell chat`, `inkwell run`) with live UTF-8 streaming, incremental KV prefix reuse, and thinking-channel formatting.

## Measured Performance (GTX 1060 6 GB · Pascal `sm_61`, Inkling-2-Mini EXL3 2.26 bpw)

All Inkwell v0.1.2 numbers measured with default settings (zero KV/DP4A/INT8 flags):

| Context | Prefill (`chunk=1024`) | Decode | Peak VRAM | Notes |
|---|---:|---:|---:|---|
| Short (`base4`) | — | **41.5 tok/s** (24.1 ms/tok) | 5,068 MiB | Auto-F16 KV, bit-exact `md5 5cbe8e06` |
| 512 tok | **358.5 tok/s** | — | 5,206 MiB | Auto-INT8 `dp4a` (`forced32=32/32`) |
| 4,096 tok | **354.5 tok/s** | — | 5,206 MiB | Auto-F16 KV + auto-INT8 `dp4a` (`top1=1.0`, `mean_kld=0.0034`) |
| 65,536 tok (64K) | — | **29.8 tok/s** (33.5 ms/tok) | 5,064 MiB | Auto-`K8V4` paired head-major + `dp4a`, `md5 b6a4701c` |

### vs. Inkwell v0.1.1, v0.1.0, and Upstream `llama.cpp` (`e087c6c`, GTX 1060 6 GB)

Comparing **Inkwell v0.1.2** (`EXL3 2.26 bpw`, default settings) against **Inkwell v0.1.1** (`2ef6923`), **Inkwell v0.1.0** (`2adcf77`), and upstream **`llama.cpp`** (`Inkling-2-Mini-UD-IQ2_XXS.gguf`, `2.06 bpw`, tuned `-ngl 99 -ot ".ffn_.*_exps.=CPU" -fa 1 -b 512 -ub 512`; default `-b 2048` and `-ncmoe` OOM on 6 GB VRAM):

| Metric | Inkwell v0.1.2 | Inkwell v0.1.1 | Inkwell v0.1.0 | `llama.cpp` (`2.06 bpw`) | v0.1.2 vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| Short decode | **41.5 tok/s** | 40.5 tok/s | 36.9 tok/s | 7.5 tok/s | **5.5×** |
| Decode @ 64K ctx | **29.8 tok/s** | 25.8 tok/s | OOM *(max 16K: 19.1)* | OOM | fits in 5,064 MiB |
| Prefill 512 (`pp512`) | **358.5 tok/s** | 250.5 tok/s | 116.5 tok/s | 108.1 tok/s | **3.3×** |
| Prefill 4,096 (`pp4096`) | **354.5 tok/s** | 232.8 tok/s | 119.5 tok/s | 164.3 tok/s | **2.16×** |

*(Validated up to 64K context on 6 GB VRAM with automatic `K8V4` quantization above 8,192 tokens; `sm_60` `HFMA2` and `sm_75+` `IMMA` paths verified via `cuobjdump` SASS inspection and emulation quality gates.)*

## Quick Install (Linux x86_64 · CUDA 12)

```bash
curl -fsSL https://raw.githubusercontent.com/ash-eriga/inkwell/master/install.sh | sh
```

Requires an NVIDIA driver + CUDA 12 runtime (`libcudart.so.12`, `libcublas.so.12`). Updates and rollbacks are built in:

```bash
inkwell update              # download latest release, verify SHA-256, swap atomically
inkwell update --check      # check for updates without installing
inkwell update --rollback   # switch back to the previous installed version
```

## Build from Source

**Requirements:** Linux x86_64, NVIDIA GPU (`sm_60` Tesla P100, `sm_61` Pascal tuned, `sm_75+` Turing/Ampere/Ada/Hopper), CUDA Toolkit 12.x, Rust toolchain (`cargo`), and `cmake`.

1. Build the patched `ggml` dependency (see [third_party/ggml/README.md](third_party/ggml/README.md) for full details):

```bash
git clone https://github.com/ggml-org/llama.cpp.git third_party/ggml/ggml-src
cd third_party/ggml/ggml-src
git checkout cbb1c1c50bba81929387dea473873d1df87a6212
git am ../patches/000[1-8]-*.patch
git apply ../patches/0009-uncommitted-ggml-cuda.patch
cmake -B build-inkwell-dp4a -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="60;61;75;80;86;89;90" -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=OFF -DGGML_SSE42=OFF -DGGML_F16C=OFF -DGGML_FMA=OFF \
  -DGGML_BMI2=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF \
  -DCMAKE_BUILD_RPATH='$ORIGIN' -DCMAKE_INSTALL_RPATH='$ORIGIN' \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
cmake --build build-inkwell-dp4a -j --target ggml ggml-base ggml-cuda ggml-cpu
cd ../../..
```

2. Build Inkwell:

```bash
cargo build --release
# Optional: compile only for your GPU arch for faster builds (e.g. sm_61 or sm_86)
# INKWELL_CUDA_ARCHS=61 cargo build --release
```

The compiled binary is at `target/release/inkwell`. Add `third_party/ggml/ggml-src/build-inkwell-dp4a/bin` (and CUDA `lib64` if non-standard) to `LD_LIBRARY_PATH`, or install a small wrapper script in `~/.local/bin/inkwell`.

**Runtime notes.** The wrapper script generated by `inkwell update` exports two
environment variables that matter when running `target/release/inkwell` directly:

- `GGML_PASCAL_GRAPHS=1` — enables the patched ggml's CUDA-graph decode path
  (patch 0008 gates graph compute on this variable; 0009 additionally force-disables
  graphs for `cc < Volta` unless it is set). Without it, decode measured ~25% slower
  on an RTX 2060 (sm_75) with the same binary: 39.3 → 52.7 tok/s (2.26bpw EXL3 model,
  ctx 12288, temp 0). Prefill is unaffected.
- `INKWELL_PREFILL_CHUNK=1024` — matches the runner default (clamped 1..1024);
  exported explicitly by the wrapper for clarity.

Ubuntu note: on Ubuntu 26.04 the NVIDIA repository ships CUDA 13.x only; the
multiverse `nvidia-cuda-toolkit` (12.4) builds Inkwell + patched ggml cleanly
(the driver installs separately). On small machines, single-arch builds
(`CMAKE_CUDA_ARCHITECTURES="<arch>"` for ggml + `INKWELL_CUDA_ARCHS=<arch>` for
cargo) cut build time dramatically — measured: ggml 39 min, inkwell 2 min on
2 cores with arch "75".


## Quick Start

### Interactive Chat & Model Picker

```bash
inkwell chat                    # opens EXL3 local + Hugging Face preset picker
inkwell chat ~/models/inkling --ctx 4096 --effort none
```

### One-Shot Generation

```bash
inkwell run ~/models/inkling -p "Explain trellis quantization in 3 bullet points." --max-tokens 256
```

### OpenAI-Compatible Server

```bash
inkwell serve                   # opens EXL3 model picker & auto-downloader
inkwell serve ~/models/inkling --host 127.0.0.1 --port 8080 --ctx 4096
```

Test with `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true,
    "max_tokens": 128
  }'
```

## Workspace Layout

- `inkwell-cli/` — CLI (`serve`, `chat`, `run`, benchmark harness)
- `crates/inkwell-cuda/` — Custom CUDA kernels (`kernels.cu`, `prefill.cu`) and FFI bindings
- `crates/inkwell-run/` — Model loader, graph execution, MoE cache/pager, chunked prefill driver
- `crates/inkwell-tokenizer/` — Byte-level GPT-4o BPE tokenizer with special-token support
- `crates/inkwell-sampler/` — Penalty & top-k/top-p/min-p/temperature sampler
- `crates/inkwell-{core,gguf,st,model,kv,pager,graph,spec,ggml}/` — Core runtime crates
- `docs/` — Architecture and porting notes
- `opt/` — Kernel microbenchmarks, optimization ledger, and measurement scripts

## Credits & Acknowledgments

- **LoopCD (Loop-wise Contrastive Decoding):** enabled by default (`adaptive`, optional via `--no-loopcd` / `--loopcd off` or `l` in the interactive model picker). Based on Weihao Liu, Huangjie Zheng, Tianrong Chen, Rohit Dilip, Richard He Bai, Yizhu Jiao, Yuyang Wang, and Ruixiang Zhang (Apple), *"Decoding Looped Transformers Better for (Almost) Free"* ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185)). Our Inkling-2-Mini adaptive margin-gated rule (`w_eff = omega * (1 - (p1 - p2))`, `omega = 0.5`) and control/special-token protection design are credited to and modeled on **[oMLX](https://github.com/jundot/omlx)** ([jundot/omlx#5640](https://github.com/jundot/omlx/pull/5640), Apache-2.0).
- **EXL3 / QTIP:** trellis quantization and Hadamard incoherence processing follow Tseng et al., *"QTIP: Quantization with Trellises and Incoherence Processing"* ([arXiv:2406.11235](https://arxiv.org/abs/2406.11235)) and the ExLlamaV3 format.
- **ggml:** backend tensor runtime derived from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).

## License

MIT — see [LICENSE](LICENSE).
