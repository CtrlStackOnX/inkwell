#!/usr/bin/env sh
# Package a self-contained Linux x86_64 CUDA 12 release tarball and SHA256SUMS.
#
# Usage:
#   scripts/package-release.sh <version-tag> <inkwell-bin> <ggml-lib-dir> <cuda-lib-dir> [out-dir]
#
# Bundles:
#   - inkwell (with $ORIGIN/lib RUNPATH)
#   - lib/libggml*.so* (baseline x86-64 libggml-cpu, $ORIGIN RUNPATH)
#   - lib/libcudart.so.12, libcublas.so.12, libcublasLt.so.12 (unmodified, per
#     NVIDIA CUDA Toolkit EULA Sections 2.2, 2.3, and 2.6 Attachment A)
set -eu

if [ "$#" -lt 4 ]; then
  echo "usage: $0 <version-tag> <inkwell-bin> <ggml-lib-dir> <cuda-lib-dir> [out-dir]" >&2
  exit 2
fi

TAG="$1"
BIN="$2"
GGML_LIB="$3"
CUDA_LIB="$4"
OUT_DIR="${5:-dist}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

[ -f "$BIN" ] || { echo "error: inkwell binary not found: $BIN" >&2; exit 1; }
[ -d "$GGML_LIB" ] || { echo "error: ggml lib dir not found: $GGML_LIB" >&2; exit 1; }
[ -d "$CUDA_LIB" ] || { echo "error: CUDA lib dir not found: $CUDA_LIB" >&2; exit 1; }

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

ASSET="inkwell-${TAG}-linux-x86_64-cuda12.tar.gz"
STAGE="$OUT_DIR/stage-${TAG}"
rm -rf "$STAGE"
mkdir -p "$STAGE/lib"

cp -a "$BIN" "$STAGE/inkwell"
chmod 755 "$STAGE/inkwell"

# Copy ggml shared libraries and their SONAME symlinks.
for f in "$GGML_LIB"/libggml.so* "$GGML_LIB"/libggml-base.so* "$GGML_LIB"/libggml-cpu.so* "$GGML_LIB"/libggml-cuda.so*; do
  [ -e "$f" ] && cp -a "$f" "$STAGE/lib/"
done

# Bundle unmodified CUDA 12 redistributable runtime libraries
# (NVIDIA CUDA Toolkit EULA Sections 2.2, 2.3, and 2.6 Attachment A).
for base in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
  if [ ! -e "$CUDA_LIB/$base" ]; then
    echo "error: missing $base in $CUDA_LIB" >&2
    exit 1
  fi
  real="$(readlink -f "$CUDA_LIB/$base")"
  real_name="$(basename "$real")"
  cp -a "$real" "$STAGE/lib/$real_name"
  if [ "$real_name" != "$base" ]; then
    ln -sfn "$real_name" "$STAGE/lib/$base"
  fi
done

cat > "$STAGE/lib/CUDA_EULA_NOTICE.txt" <<'NOTICE'
This distribution bundles unmodified NVIDIA CUDA Toolkit runtime shared
libraries (libcudart.so.12, libcublas.so.12, libcublasLt.so.12) in accordance
with the NVIDIA CUDA Toolkit End User License Agreement (EULA), Sections 2.2
(Distribution), 2.3 (Operating Systems), and 2.6 (Attachment A — Linux
redistributable components).
NOTICE

# Verify $ORIGIN/lib RPATH/RUNPATH on the inkwell binary.
if ! readelf -d "$STAGE/inkwell" | grep -E 'RPATH|RUNPATH' | grep -q '\$ORIGIN/lib'; then
  echo "error: $STAGE/inkwell is missing \$ORIGIN/lib RPATH/RUNPATH" >&2
  exit 1
fi
echo "OK: $STAGE/inkwell has \$ORIGIN/lib RPATH/RUNPATH"

# Verify baseline x86-64 ISA safety (no unguarded AVX/FMA/BMI2).
"$SCRIPT_DIR/check-baseline-isa.sh" "$STAGE/inkwell" "$STAGE/lib"

# Smoke-test the staged binary with an empty LD_LIBRARY_PATH from a neutral dir,
# and verify its compiled version matches the requested release tag.
EXP_VER="${TAG#v}"
GOT_VER="$(cd / && env -u LD_LIBRARY_PATH "$STAGE/inkwell" --version)"
echo "$GOT_VER"
if [ "$GOT_VER" != "inkwell $EXP_VER" ]; then
  echo "error: staged binary reports '$GOT_VER', expected 'inkwell $EXP_VER' for tag '$TAG'" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
tar -C "$STAGE" -czf "$OUT_DIR/$ASSET" .
(
  cd "$OUT_DIR"
  sha256sum "$ASSET" > SHA256SUMS
)
echo "Packaged $OUT_DIR/$ASSET and $OUT_DIR/SHA256SUMS"
