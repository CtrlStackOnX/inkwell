#!/usr/bin/env sh
# Verify that release ELF binaries stay x86-64 baseline-safe (no unguarded AVX/AVX2/FMA/BMI2).
# Usage: scripts/check-baseline-isa.sh <inkwell-binary> <lib-dir>
set -eu

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <inkwell-binary> <lib-dir>" >&2
  exit 2
fi

BIN="$1"
LIBDIR="$2"
FAIL=0

check_lib() {
  f="$1"
  [ -f "$f" ] || return 0
  bad="$(objdump -d --no-show-raw-insn "$f" | awk '
    /^[[:space:]]+[0-9a-f]+:/ {
      m=$2
      if (m ~ /^(pext|pdep|shlx|shrx|sarx|bzhi|mulx|rorx|vfmadd|vfmsub|vfnmadd|vfnmsub|vmovdqu|vmovdqa|vpadd|vpxor|vzeroupper|vperm|vinsert|vextract|vbroadcast|vadd|vmul|vsub|vdiv|vcvt)/) bad++
    }
    END { print bad+0 }
  ')"
  if [ "$bad" -ne 0 ]; then
    echo "FAIL: $f contains $bad x86-64-v3 (AVX/FMA/BMI2) instructions" >&2
    FAIL=1
  else
    echo "OK: $f (0 AVX/FMA/BMI2 instructions)"
  fi
}

for lib in "$LIBDIR"/libggml-cpu.so* "$LIBDIR"/libggml-base.so* "$LIBDIR"/libggml-cuda.so* "$LIBDIR"/libggml.so*; do
  [ -f "$lib" ] && [ ! -L "$lib" ] && check_lib "$lib"
done

# For the Rust inkwell binary, AVX2 instructions are permitted ONLY inside
# explicitly runtime-dispatched symbols (CPUID-guarded via is_x86_feature_detected!).
unguarded="$(objdump -d --no-show-raw-insn "$BIN" | awk '
  /^[0-9a-f]+ <.*>:/ { fn=$0 }
  /^[[:space:]]+[0-9a-f]+:[[:space:]]+(pext|pdep|shlx|shrx|sarx|bzhi|mulx|rorx|vfmadd|vfmsub|vfnmadd|vfnmsub|vmovdqu|vmovdqa|vpadd|vpxor|vzeroupper|vperm)/ {
    if (fn !~ /(avx2|AVX2|__mm256|aho_corasick.*dfa.*build_from_noncontiguous)/) {
      print fn
    }
  }
' | sort -u)"

if [ -n "$unguarded" ]; then
  echo "FAIL: $BIN has unguarded AVX/FMA/BMI2 instructions in:" >&2
  echo "$unguarded" >&2
  FAIL=1
else
  echo "OK: $BIN (all AVX2 instructions are runtime-dispatched)"
fi

exit "$FAIL"
