#!/usr/bin/env bash
# Launch stock SGLang 0.5.23 (okc-real container) on the REAL Muse Spark Open checkpoint at TP1,
# with the expert pager shim from rig/real (sitecustomize.py). Rig-only.
#
#   launch.sh [extra sglang flags...]        (run on the host; re-execs itself in okc-real)
#
# Env: PORT 30100  CHUNK 24576  MEM_FRAC 0.85  MAX_TOTAL_TOKENS 140000  SWA_RATIO 0.5  RECORD_DIR (unset = no recording)
#      PACK 1 (processed-expert store /nvme/pack; BUILD_PACK 1 fills missing layers at startup)
#      RAM_CACHE_GB 130 (pinned LRU of packed experts, filled by decode; 0 = page cache only)
#      GPU_CACHE_GB 11 (decode-only GPU LRU of experts, released before prefill chunks)
#      SELFTEST (json, unset = none)  RADIX 0 (1 = keep the radix cache)  LOG rig/real/logs/server-<time>.log
#      NO_LOCK 0  EXTRA_ENV "K=V ..."
# Holds /work/.gpu.lock (flock) for the server's lifetime. Stop with ctl.sh stop.
set -euo pipefail
if [[ ! -d /sgl-workspace ]]; then
  exec docker exec -d \
    -e PORT -e GPU_CACHE_GB -e SWA_RATIO -e RAM_CACHE_GB -e RECORD_TAPS -e PACK -e BUILD_PACK -e CHUNK -e MEM_FRAC -e MAX_TOTAL_TOKENS -e RECORD_DIR -e SELFTEST -e RADIX -e LOG -e NO_LOCK -e EXTRA_ENV \
    okc-real bash /work/serving/rig/real/launch.sh "$@"
fi
RIG=/work/serving/rig/real
mkdir -p $RIG/logs
PORT=${PORT:-30100}
LOG=${LOG:-$RIG/logs/server-$(date +%m%d-%H%M%S).log}
export PYTHONPATH=$RIG${PYTHONPATH:+:$PYTHONPATH}
export RIG_PAGER_MODEL=/nvme/muse
[[ -n ${RECORD_DIR:-} ]] && export RIG_RECORD_DIR=$RECORD_DIR
[[ -n ${RECORD_TAPS:-} ]] && export RIG_RECORD_TAPS=$RECORD_TAPS
[[ -n ${SELFTEST:-} ]] && export RIG_SELFTEST=$SELFTEST
[[ ${PACK:-1} == 1 ]] && export RIG_PACK_DIR=/nvme/pack RIG_BUILD_PACK=${BUILD_PACK:-1} RIG_RAM_CACHE_GB=${RAM_CACHE_GB:-130} RIG_GPU_CACHE_GB=${GPU_CACHE_GB:-11}
export SGLANG_TIMEOUT_KEEP_ALIVE=3600
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0  # /health must not queue a 1-token generate (minutes here)
for kv in ${EXTRA_ENV:-}; do export "$kv"; done

ARGS=(
  --model-path /nvme/muse
  --tp-size 1
  --quantization modelopt_fp4 --moe-runner-backend marlin
  --disable-prefill-cuda-graph --disable-decode-cuda-graph
  --disable-overlap-schedule
  --swa-full-tokens-ratio "${SWA_RATIO:-0.5}"
  --chunked-prefill-size "${CHUNK:-24576}" --max-prefill-tokens "${CHUNK:-24576}"
  --context-length 131072
  --mem-fraction-static "${MEM_FRAC:-0.85}"
  --max-total-tokens "${MAX_TOTAL_TOKENS:-140000}"
  --random-seed 1234
  --skip-server-warmup
  --watchdog-timeout 3600
  --host 127.0.0.1 --port "$PORT"
)
[[ ${RADIX:-0} == 1 ]] || ARGS+=(--disable-radix-cache)
ARGS+=("$@")
export RIG_SERVER_FLAGS="${ARGS[*]}"
cd /tmp
{
  echo "# $(date -Is) pager server"
  env | grep -E '^(SGLANG_|PYTHONPATH|RIG_)' | sort | sed 's/^/# env /'
  echo "# python -m sglang.launch_server ${ARGS[*]}"
} > "$LOG"
echo "log: $LOG"
LOCK=()
[[ ${NO_LOCK:-0} == 1 ]] || LOCK=(flock /work/.gpu.lock)
exec "${LOCK[@]}" python -m sglang.launch_server "${ARGS[@]}" >> "$LOG" 2>&1
