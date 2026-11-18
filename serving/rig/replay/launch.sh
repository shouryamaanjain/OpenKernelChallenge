#!/usr/bin/env bash
# Launch the DFLASH replay server (stock SGLang 0.5.23 in okc-real + rig/replay shims). Rig-only.
#
#   launch.sh [extra sglang flags...]      (run on the host; re-execs itself detached in okc-real)
#
# Env: PORT 30210  CHUNK 16384  MEM_FRAC 0.80  MAX_TOTAL_TOKENS 65536  OVERLAP 1 (0 = --disable-overlap-schedule)
#      DRAFT_GRAPH 1 (0 = --disable-cuda-graph: draft runs eager too)  LOG rig/replay/logs/server-<time>.log
#      RECORDS /nvme/records/night1   OUT /nvme/replay   NO_LOCK 0   EXTRA_ENV "K=V ..."
#      TREE <checkout>/python (default: the image's stock tree)
# Holds /work/.gpu.lock (flock) for the server's lifetime. Stop with ctl.sh stop.
set -euo pipefail
if [[ ! -d /sgl-workspace ]]; then
  exec docker exec -d -e PORT -e CHUNK -e MEM_FRAC -e MAX_TOTAL_TOKENS -e OVERLAP -e DRAFT_GRAPH -e LOG \
    -e RECORDS -e OUT -e NO_LOCK -e EXTRA_ENV -e TREE okc-real bash /work/serving/rig/replay/launch.sh "$@"
fi
RIG=/work/serving/rig/replay
mkdir -p $RIG/logs
PORT=${PORT:-30210}
LOG=${LOG:-$RIG/logs/server-$(date +%m%d-%H%M%S).log}
export PYTHONPATH=$RIG
if [[ -n ${TREE:-} ]]; then  # an SGLang checkout's python/ dir, after the shim; Rust extensions from the image
  export PYTHONPATH=$RIG:$TREE RIG_STOCK_EXT_DIR=/sgl-workspace/sglang/python
fi
export RIG_REPLAY=1 RIG_REPLAY_RECORDS=${RECORDS:-/nvme/records/night1} RIG_REPLAY_OUT=${OUT:-/nvme/replay}
export SGLANG_TIMEOUT_KEEP_ALIVE=3600
for kv in ${EXTRA_ENV:-}; do export "$kv"; done

ARGS=(
  --model-path /nvme/muse
  --speculative-draft-model-path /nvme/dflash2
  --speculative-algorithm DFLASH --speculative-num-draft-tokens 8
  --speculative-draft-attention-backend fa4
  --tp-size 1
  --quantization modelopt_fp4 --moe-runner-backend marlin
  --load-format dummy --speculative-draft-load-format auto
  --mm-feature-transport cpu
  --context-length 131072
  --chunked-prefill-size "${CHUNK:-16384}"
  --mem-fraction-static "${MEM_FRAC:-0.80}"
  --max-total-tokens "${MAX_TOTAL_TOKENS:-65536}"
  --max-running-requests 32 --cuda-graph-max-bs-decode 32
  --disable-radix-cache --disable-prefill-cuda-graph
  --random-seed 1234
  --skip-server-warmup
  --watchdog-timeout 900
  --host 127.0.0.1 --port "$PORT"
)
[[ ${OVERLAP:-1} == 1 ]] || ARGS+=(--disable-overlap-schedule)
[[ ${DRAFT_GRAPH:-1} == 1 ]] || ARGS+=(--disable-cuda-graph)
ARGS+=("$@")
cd /tmp
{
  echo "# $(date -Is) replay server"
  env | grep -E '^(SGLANG_|PYTHONPATH|RIG_)' | sort | sed 's/^/# env /'
  echo "# sglang imported from: $(cd /tmp && python -c 'import sglang, os; print(os.path.dirname(sglang.__file__))' 2>&1 | tail -1)"
  echo "# python -m sglang.launch_server ${ARGS[*]}"
} > "$LOG"
echo "log: $LOG"
LOCK=()
[[ ${NO_LOCK:-0} == 1 ]] || LOCK=(flock /work/.gpu.lock)
exec "${LOCK[@]}" python -m sglang.launch_server "${ARGS[@]}" >> "$LOG" 2>&1
