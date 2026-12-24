#!/usr/bin/env bash
set -euo pipefail

TAG="${1:?usage: $0 <tag> [summary_file]}"
SUMMARY_FILE="${2:-}"

export VVCORE_BUILD_DOWNLOAD_AND_COPY_ORT=0

echo "==> Building libvoicevox_core.so (c-api profile)"
cargo build -p voicevox_core_c_api --features load-onnxruntime --profile c-api

STAGE="dist/voicevox_core-linux-x64-${TAG}"
rm -rf "${STAGE}"
mkdir -p "${STAGE}/include" "${STAGE}/lib"
sed 's:^//\(#define VOICEVOX_LOAD_ONNXRUNTIME\)$:\1:' \
  crates/voicevox_core_c_api/include/voicevox_core.h \
  > "${STAGE}/include/voicevox_core.h"
cp -v target/c-api/libvoicevox_core.so "${STAGE}/lib/"
cp -v LICENSE "${STAGE}/"
echo "${TAG}" > "${STAGE}/VERSION"

ARCHIVE="voicevox_core-linux-x64-${TAG}.tar.gz"
tar -czf "dist/${ARCHIVE}" -C dist "voicevox_core-linux-x64-${TAG}"
(cd dist && sha256sum "${ARCHIVE}" > "${ARCHIVE}.sha256")
SHA_LINE="$(cat "dist/${ARCHIVE}.sha256")"
echo "${SHA_LINE}"

echo "==> Downloading pinned ORT 1.23.2, Open JTalk dict 1.11.1, and 0.vvm"
TEST_DIR="/tmp/vvtest"
mkdir -p "${TEST_DIR}"

if [[ ! -f "${TEST_DIR}/ort.tgz" ]]; then
  curl -fsSL -o "${TEST_DIR}/ort.tgz" \
    "https://github.com/VOICEVOX/onnxruntime-builder/releases/download/voicevox_onnxruntime-1.23.2/voicevox_onnxruntime-linux-x64-1.23.2.tgz"
  echo "0860cfbd5a80201b1bf95cae13ca2db8dc01f32f5674cc8193146047a9212fdb  ${TEST_DIR}/ort.tgz" | sha256sum -c -
  tar -xzf "${TEST_DIR}/ort.tgz" -C "${TEST_DIR}"
fi

if [[ ! -f "${TEST_DIR}/dict.tar.gz" ]]; then
  curl -fsSL -o "${TEST_DIR}/dict.tar.gz" \
    "https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz"
  echo "fe6ba0e43542cef98339abdffd903e062008ea170b04e7e2a35da805902f382a  ${TEST_DIR}/dict.tar.gz" | sha256sum -c -
  tar -xzf "${TEST_DIR}/dict.tar.gz" -C "${TEST_DIR}"
fi

if [[ ! -f "${TEST_DIR}/0.vvm" ]]; then
  curl -fsSL -o "${TEST_DIR}/0.vvm" \
    "https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.1/0.vvm"
fi

ORT_SO="$(find "${TEST_DIR}" -name "libvoicevox_onnxruntime.so*" -type f | head -n 1)"
DICT_DIR="${TEST_DIR}/open_jtalk_dic_utf_8-1.11"
VVM="${TEST_DIR}/0.vvm"
JEMALLOC="/usr/lib/x86_64-linux-gnu/libjemalloc.so.2"
STAGE_ABS="$(cd "${STAGE}" && pwd)"

echo "==> Compiling C smoke & RSS benchmark harness"
gcc -O2 -I"${STAGE}/include" scripts/smoke_rss.c \
  -L"${STAGE}/lib" -lvoicevox_core \
  -Wl,-rpath,"${STAGE_ABS}/lib" \
  -o "${TEST_DIR}/smoke_rss"

BENCH_LOG="${TEST_DIR}/smoke_rss.log"
: > "${BENCH_LOG}"

run_case() {
  local label="$1"
  shift
  echo "=== MODE: ${label} ===" | tee -a "${BENCH_LOG}"
  LD_LIBRARY_PATH="${STAGE_ABS}/lib" \
  LD_PRELOAD="${JEMALLOC}" \
  env \
    MALLOC_CONF="background_thread:true,dirty_decay_ms:500,muzzy_decay_ms:0,narenas:2" \
    "$@" \
    "${TEST_DIR}/smoke_rss" "${ORT_SO}" "${DICT_DIR}" "${VVM}" \
      "${TEST_DIR}/${label}.wav" "${TEST_DIR}/${label}_long.wav" \
    | tee -a "${BENCH_LOG}"
}

run_case "upstream_default" \
  VV_CORE_ORT_ARENA=default \
  VV_CORE_ARENA_SHRINK=false \
  VV_CORE_GLOBAL_THREADS=0 \
  VV_CORE_TALK_ONLY=false \
  VV_CORE_LAZY_JTALK=false \
  VV_CORE_PURGE_JTALK_ON_EMPTY=false \
  VV_CORE_DECODE_CHUNK_FRAMES=0 \
  VV_CORE_ORT_DISABLE_PREPACKING=false \
  VV_CORE_PURGE_ALLOCATOR=false \
  VV_CORE_MMAP_VVM=false \
  VV_CORE_ORT_MEM_PATTERN=true \
  VV_CORE_ORT_FLUSH_TO_ZERO=false

run_case "fork_disabled" \
  VV_CORE_ORT_ARENA=disabled \
  VV_CORE_ARENA_SHRINK=true \
  VV_CORE_GLOBAL_THREADS=2 \
  VV_CORE_TALK_ONLY=true \
  VV_CORE_LAZY_JTALK=true \
  VV_CORE_PURGE_JTALK_ON_EMPTY=true \
  VV_CORE_DECODE_CHUNK_FRAMES=250 \
  VV_CORE_ORT_DISABLE_PREPACKING=false \
  VV_CORE_PURGE_ALLOCATOR=true \
  VV_CORE_MMAP_VVM=true \
  VV_CORE_ORT_MEM_PATTERN=true \
  VV_CORE_ORT_FLUSH_TO_ZERO=true

run_case "fork_disabled_no_prepack" \
  VV_CORE_ORT_ARENA=disabled \
  VV_CORE_ARENA_SHRINK=true \
  VV_CORE_GLOBAL_THREADS=2 \
  VV_CORE_TALK_ONLY=true \
  VV_CORE_LAZY_JTALK=true \
  VV_CORE_PURGE_JTALK_ON_EMPTY=true \
  VV_CORE_DECODE_CHUNK_FRAMES=250 \
  VV_CORE_ORT_DISABLE_PREPACKING=true \
  VV_CORE_PURGE_ALLOCATOR=true \
  VV_CORE_MMAP_VVM=true \
  VV_CORE_ORT_MEM_PATTERN=true \
  VV_CORE_ORT_FLUSH_TO_ZERO=true

run_case "fork_shared" \
  VV_CORE_ORT_ARENA=shared \
  VV_CORE_ARENA_SHRINK=true \
  VV_CORE_GLOBAL_THREADS=2 \
  VV_CORE_TALK_ONLY=true \
  VV_CORE_LAZY_JTALK=true \
  VV_CORE_PURGE_JTALK_ON_EMPTY=true \
  VV_CORE_DECODE_CHUNK_FRAMES=250 \
  VV_CORE_ORT_DISABLE_PREPACKING=false \
  VV_CORE_PURGE_ALLOCATOR=true \
  VV_CORE_MMAP_VVM=true \
  VV_CORE_ORT_MEM_PATTERN=true \
  VV_CORE_ORT_FLUSH_TO_ZERO=true

echo "==> Verifying PCM parity vs upstream_default"
PARITY_LOG="${TEST_DIR}/parity.log"
python3 - << 'PY' | tee "${PARITY_LOG}"
import struct, wave

def read_pcm(path):
    with wave.open(path, "rb") as w:
        params = w.getparams()
        raw = w.readframes(w.getnframes())
        samples = struct.unpack(f"<{len(raw)//2}h", raw)
        return params, samples

base_p, base_s = read_pcm("/tmp/vvtest/upstream_default.wav")
base_lp, base_ls = read_pcm("/tmp/vvtest/upstream_default_long.wav")
for name in ("fork_disabled", "fork_disabled_no_prepack", "fork_shared"):
    p, s = read_pcm(f"/tmp/vvtest/{name}.wav")
    assert p[:3] == base_p[:3], f"{name} wav format mismatch: {p} vs {base_p}"
    assert len(s) == len(base_s), f"{name} length mismatch: {len(s)} vs {len(base_s)}"
    max_diff = max(abs(a - b) for a, b in zip(base_s, s))
    print(f"PCM_PARITY_SHORT mode={name} samples={len(s)} max_abs_diff={max_diff}")
    assert max_diff <= 16, f"{name} short PCM diff too large: {max_diff}"

    lp, ls = read_pcm(f"/tmp/vvtest/{name}_long.wav")
    assert lp[:3] == base_lp[:3], f"{name} long wav format mismatch: {lp} vs {base_lp}"
    assert len(ls) == len(base_ls), f"{name} long length mismatch: {len(ls)} vs {len(base_ls)}"
    ldiffs = [abs(a - b) for a, b in zip(base_ls, ls)]
    lmax = max(ldiffs)
    lmean = sum(ldiffs) / len(ldiffs)
    print(f"PCM_PARITY_LONG mode={name} samples={len(ls)} max_abs_diff={lmax} mean_abs_diff={lmean:.4f}")
    if name == "fork_disabled_no_prepack":
        assert lmax <= 64 and lmean < 1.0, f"{name} long PCM diff too large: max={lmax} mean={lmean:.4f}"
    else:
        assert lmax <= 16, f"{name} long PCM diff too large: {lmax}"
PY

if [[ -n "${SUMMARY_FILE}" ]]; then
  mkdir -p "$(dirname "${SUMMARY_FILE}")"
  python3 - "${BENCH_LOG}" "${PARITY_LOG}" "${SHA_LINE}" > "${SUMMARY_FILE}" << 'PY'
import re, sys

bench_text = open(sys.argv[1], encoding="utf-8").read()
parity_lines = [l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
sha_line = sys.argv[3]

modes = {}
cur = None
for line in bench_text.splitlines():
    m = re.match(r"^=== MODE: (\S+) ===$", line)
    if m:
        cur = m.group(1)
        modes[cur] = {}
        continue
    if cur is None:
        continue
    if line.startswith("RSS_METRIC "):
        kv = dict(p.split("=", 1) for p in line.split()[1:])
        modes[cur][f"rss:{kv['stage']}"] = kv
    elif line.startswith("PERF_METRIC "):
        kv = dict(p.split("=", 1) for p in line.split()[1:])
        modes[cur][f"perf:{kv['stage']}"] = kv

print("| Mode | Load HWM | Peak HWM | Post-Unload RSS (imm) | Load Wall | Long CPU | Stream TTFB |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for name in ("upstream_default", "fork_disabled", "fork_disabled_no_prepack", "fork_shared"):
    d = modes.get(name, {})
    load_hwm = d.get("rss:after_load_vvm", {}).get("hwm_mb", "-")
    peak_hwm = d.get("rss:after_adaptive_stream", {}).get("hwm_mb", "-")
    unload_rss = d.get("rss:after_unload_immediate", {}).get("rss_mb", "-")
    load_wall = d.get("perf:load_vvm", {}).get("wall_ms", "-")
    long_cpu = d.get("perf:tts_long", {}).get("cpu_ms", "-")
    ttfb = d.get("perf:adaptive_stream_long", {}).get("ttfb_ms", "-")
    print(f"| `{name}` | {load_hwm} MB | {peak_hwm} MB | {unload_rss} MB | {load_wall} ms | {long_cpu} ms | {ttfb} ms |")

print("")
print("```text")
for pl in parity_lines:
    print(pl)
print("```")
print("")
print(f"SHA-256: `{sha_line}`")
PY
fi
