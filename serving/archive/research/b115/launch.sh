#!/usr/bin/env bash
# b115: launch the DFLASH replay server with the b115 shims (copy of rig/replay/launch.sh; rig-only).
#   launch.sh [extra sglang flags...]      (run on the host; re-execs itself detached in okc-real)
# Env: PORT 30215  CHUNK 16384  MEM_FRAC 0.80  MAX_TOTAL_TOKENS 200000  OVERLAP 1  DRAFT_GRAPH 1
#      LOG /work/serving/rig/logs/b115-server-<time>.log  RECORDS /nvme/records  OUT /nvme/b115
#      TREE /work/serving/snap-PL9q12/python (an SGLang checkout's python/ dir)  B115_CTX_KEEP 4096
#      EXTRA_ENV "K=V ..."
# No /work/.gpu.lock here: the caller holds rig/gpu_slot.sh. Stop with rig/replay/ctl.sh stop 30215.
set -euo pipefail
if [[ ! -d /sgl-workspace ]]; then
  exec docker exec -d -e PORT -e CHUNK -e MEM_FRAC -e MAX_TOTAL_TOKENS -e OVERLAP -e DRAFT_GRAPH -e LOG \
    -e RECORDS -e OUT -e EXTRA_ENV -e TREE -e B115_CTX_KEEP okc-real bash /work/serving/research/b115/launch.sh "$@"
fi
RIG=/work/serving/research/b115
PORT=${PORT:-30215}
LOG=${LOG:-/work/serving/rig/logs/b115-server-$(date +%m%d-%H%M%S).log}
TREE=${TREE:-/work/serving/snap-PL9q12/python}
export PYTHONPATH=$RIG:$TREE RIG_STOCK_EXT_DIR=/sgl-workspace/sglang/python
export RIG_REPLAY=1 RIG_REPLAY_RECORDS=${RECORDS:-/nvme/records} RIG_REPLAY_OUT=${OUT:-/nvme/b115}
export B115_CTX_KEEP=${B115_CTX_KEEP:-4096}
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
  --max-total-tokens "${MAX_TOTAL_TOKENS:-200000}"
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
  echo "# $(date -Is) b115 replay server"
  env | grep -E '^(SGLANG_|PYTHONPATH|RIG_|B115_)' | sort | sed 's/^/# env /'
  echo "# sglang imported from: $(cd /tmp && python -c 'import sglang, os; print(os.path.dirname(sglang.__file__))' 2>&1 | tail -1)"
  echo "# python -m sglang.launch_server ${ARGS[*]}"
} > "$LOG"
exec python -m sglang.launch_server "${ARGS[@]}" >> "$LOG" 2>&1
