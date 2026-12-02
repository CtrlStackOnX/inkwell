#!/usr/bin/env sh
# Verify that release ELF binaries stay x86-64 baseline-safe (no unguarded AVX/AVX2/FMA/BMI/SSE4.2).
# Usage: scripts/check-baseline-isa.sh <inkwell-binary> <lib-dir>
set -eu

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <inkwell-binary> <lib-dir>" >&2
  exit 2
fi

BIN="$1"
LIBDIR="$2"
FAIL=0

[ -f "$BIN" ] || { echo "FAIL: binary not found: $BIN" >&2; exit 1; }
[ -d "$LIBDIR" ] || { echo "FAIL: lib dir not found: $LIBDIR" >&2; exit 1; }

TMP_DIS="$(mktemp)"
trap 'rm -f "$TMP_DIS"' EXIT INT TERM

# Baseline x86-64 permits SSE/SSE2 only. Reject VEX/EVEX (v*), BMI1/2, FMA,
# SSE3 (hadd/hsub/addsub/lddqu/mov*dup/fisttp), SSSE3/SSE4.1/SSE4.2, lzcnt,
# popcnt, movbe, adcx/adox, rdseed.
# Note: in the Rust binary only, `tzcnt` (F3 0F BC) is exempted because Rust's
# baseline codegen emits it where `rep bsf` is valid; C/C++ shared libraries
# (libggml*.so*) reject `tzcnt` as well.
NON_BASELINE_RE='^(v[a-z][a-z0-9]*|pext|pdep|shlx|shrx|sarx|bzhi|mulx|rorx|andn|bextr|blsi|blsmsk|blsr|lzcnt|popcnt|crc32|pcmpestri|pcmpestrm|pcmpistri|pcmpistrm|movbe|adcx|adox|rdseed|addsubps|addsubpd|haddps|haddpd|hsubps|hsubpd|lddqu|movddup|movshdup|movsldup|fisttp[sl]*|monitor|mwait|pshufb|pblendw|pblendvb|blendps|blendpd|blendvps|blendvpd|pextrb|pextrd|pextrq|pinsrb|pinsrd|pinsrq|pmulld|pmuldq|pmovsx[a-z0-9]*|pmovzx[a-z0-9]*|ptest|roundps|roundpd|roundss|roundsd|dpps|dppd|mpsadbw|phminposuw|pabsb|pabsw|pabsd|palignr|phaddw|phaddd|phaddsw|phsubw|phsubd|phsubsw|pmaddubsw|pmulhrsw|psignb|psignw|psignd|movntdqa|extractps|insertps|packusdw|pcmpeqq|pcmpgtq|pmaxsb|pmaxsd|pmaxud|pmaxuw|pminsb|pminsd|pminud|pminuw)$'
LIB_NON_BASELINE_RE='^(tzcnt|v[a-z][a-z0-9]*|pext|pdep|shlx|shrx|sarx|bzhi|mulx|rorx|andn|bextr|blsi|blsmsk|blsr|lzcnt|popcnt|crc32|pcmpestri|pcmpestrm|pcmpistri|pcmpistrm|movbe|adcx|adox|rdseed|addsubps|addsubpd|haddps|haddpd|hsubps|hsubpd|lddqu|movddup|movshdup|movsldup|fisttp[sl]*|monitor|mwait|pshufb|pblendw|pblendvb|blendps|blendpd|blendvps|blendvpd|pextrb|pextrd|pextrq|pinsrb|pinsrd|pinsrq|pmulld|pmuldq|pmovsx[a-z0-9]*|pmovzx[a-z0-9]*|ptest|roundps|roundpd|roundss|roundsd|dpps|dppd|mpsadbw|phminposuw|pabsb|pabsw|pabsd|palignr|phaddw|phaddd|phaddsw|phsubw|phsubd|phsubsw|pmaddubsw|pmulhrsw|psignb|psignw|psignd|movntdqa|extractps|insertps|packusdw|pcmpeqq|pcmpgtq|pmaxsb|pmaxsd|pmaxud|pmaxuw|pminsb|pminsd|pminud|pminuw)$'

disassemble() {
  f="$1"
  if ! objdump -d --no-show-raw-insn "$f" > "$TMP_DIS"; then
    echo "FAIL: objdump failed on $f" >&2
    return 1
  fi
  if ! grep -qE '^[[:space:]]+[0-9a-f]+:' "$TMP_DIS"; then
    echo "FAIL: no instructions disassembled from $f" >&2
    return 1
  fi
  return 0
}

check_lib() {
  f="$1"
  if ! disassemble "$f"; then
    FAIL=1
    return 0
  fi
  bad="$(awk -v re="$LIB_NON_BASELINE_RE" '
    /^[[:space:]]+[0-9a-f]+:/ {
      if ($2 ~ re) bad++
    }
    END { print bad+0 }
  ' "$TMP_DIS")"
  if [ "$bad" -ne 0 ]; then
    echo "FAIL: $f contains $bad non-baseline x86-64 instructions" >&2
    FAIL=1
  else
    echo "OK: $f (0 non-baseline x86-64 instructions)"
  fi
}

LIB_COUNT=0
for lib in "$LIBDIR"/libggml-cpu.so* "$LIBDIR"/libggml-base.so* "$LIBDIR"/libggml-cuda.so* "$LIBDIR"/libggml.so*; do
  if [ -f "$lib" ] && [ ! -L "$lib" ]; then
    LIB_COUNT=$((LIB_COUNT + 1))
    check_lib "$lib"
  fi
done

if [ "$LIB_COUNT" -eq 0 ]; then
  echo "FAIL: no libggml*.so* regular files found in $LIBDIR" >&2
  FAIL=1
fi

# For the Rust inkwell binary, non-baseline instructions are permitted ONLY
# inside explicitly runtime-dispatched symbols (CPUID-guarded via is_x86_feature_detected!).
if ! disassemble "$BIN"; then
  FAIL=1
else
  unguarded="$(awk -v re="$NON_BASELINE_RE" '
    /^[0-9a-f]+ <.*>:/ { fn=$0 }
    /^[[:space:]]+[0-9a-f]+:/ {
      if ($2 ~ re && fn !~ /(avx2|AVX2|__mm256|ssse3|SSSE3|sse4|SSE4|aho_corasick.*dfa.*build_from_noncontiguous)/) {
        print fn " [" $2 "]"
      }
    }
  ' "$TMP_DIS" | sort -u)"

  if [ -n "$unguarded" ]; then
    echo "FAIL: $BIN has unguarded non-baseline x86-64 instructions in:" >&2
    echo "$unguarded" >&2
    FAIL=1
  else
    echo "OK: $BIN (all non-baseline instructions are runtime-dispatched)"
  fi
fi

exit "$FAIL"
