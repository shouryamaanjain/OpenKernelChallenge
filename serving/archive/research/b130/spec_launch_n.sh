#!/usr/bin/env bash
# b118 copy of research/b117/spec/launch.sh (+ RADIX=1 to keep the radix cache). Original header:
# b117: launch the paged REAL Muse Spark target WITH DFLASH (real drafter) in okc-real, optionally from a tree.
# Same expert paging as rig/real/launch.sh (TP1, eager target, K=32 slots, pack /nvme/pack, pinned RAM LRU), plus the
# judge's speculative flags (DFLASH, 8 draft tokens, fa4 draft attention). The draft worker keeps its CUDA graphs;
# the target worker skips graph capture (shim research/b117/spec/sitecustomize.py). No recording.
#
#   research/b117/spec/launch.sh [extra sglang flags...]      (host; re-execs itself detached in okc-real)
#
# Env: TREE <checkout>/python (container path; unset = the image's stock tree)   LOOKUP 1 (SGLANG_OPT_DFLASH_LOOKUP)
#      PORT 30130  CHUNK 16384  MEM_FRAC 0.85  MAX_TOTAL_TOKENS 40000  SWA_RATIO 0.5  OVERLAP 1
#      RAM_CACHE_GB 100  GPU_CACHE_GB 0 (>= 6.75 to enable; 0 = off)  EXPERTS_KERNEL 0  VERIFY_ATTN 0
#      LOG (container path)  EXTRA_ENV "K=V ..."
set -euo pipefail
if [[ ! -d /sgl-workspace ]]; then
  exec docker exec -d -e TREE -e LOOKUP -e PORT -e CHUNK -e MEM_FRAC -e MAX_TOTAL_TOKENS -e SWA_RATIO -e OVERLAP \
    -e RADIX -e DRAFT_TOKENS -e RAM_CACHE_GB -e GPU_CACHE_GB -e EXPERTS_KERNEL -e VERIFY_ATTN -e LOG -e EXTRA_ENV \
    okc-real bash /work/serving/research/b130/spec_launch_n.sh "$@"
fi
SPEC=/work/serving/research/b117/spec
PORT=${PORT:-30130}
LOG=${LOG:-/work/serving/rig/logs/b117-spec-server-$(date +%m%d-%H%M%S).log}
export PYTHONPATH=$SPEC
if [[ -n ${TREE:-} ]]; then  # a checkout's python/ dir after the shim; prebuilt extensions from the image
  export PYTHONPATH=$SPEC:$TREE RIG_STOCK_EXT_DIR=/sgl-workspace/sglang/python
fi
export RIG_PAGER_MODEL=/nvme/muse RIG_PACK_DIR=/nvme/pack RIG_BUILD_PACK=0
export RIG_RAM_CACHE_GB=${RAM_CACHE_GB:-100} RIG_GPU_CACHE_GB=${GPU_CACHE_GB:-0}
# The pack holds Marlin-processed experts: the PL9 persistent experts kernel (which engages at 32 local experts,
# i.e. at the pager's K) needs its own packing, so it stays off here. Verify attention: TP1 shapes, off by default.
export SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL=$([[ ${EXPERTS_KERNEL:-0} == 1 ]] && echo 1 || echo 0)
export SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION=$([[ ${VERIFY_ATTN:-0} == 1 ]] && echo 1 || echo 0)
export SGLANG_OPT_DFLASH_LOOKUP=$([[ ${LOOKUP:-1} == 1 ]] && echo 1 || echo 0)
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_TIMEOUT_KEEP_ALIVE=3600
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
for kv in ${EXTRA_ENV:-}; do export "$kv"; done

ARGS=(
  --model-path /nvme/muse
  --speculative-draft-model-path /nvme/dflash2
  --speculative-algorithm DFLASH --speculative-num-draft-tokens ${DRAFT_TOKENS:-8}
  --speculative-draft-attention-backend fa4 --mm-feature-transport cpu
  --tp-size 1
  --quantization modelopt_fp4 --moe-runner-backend marlin
  --disable-prefill-cuda-graph
  --swa-full-tokens-ratio "${SWA_RATIO:-0.5}"
  --chunked-prefill-size "${CHUNK:-16384}" --max-prefill-tokens "${CHUNK:-16384}"
  --context-length 131072
  --mem-fraction-static "${MEM_FRAC:-0.85}"
  --max-total-tokens "${MAX_TOTAL_TOKENS:-40000}"
  --max-running-requests 4 --cuda-graph-max-bs-decode 4
  --random-seed 1234
  --skip-server-warmup
  --watchdog-timeout 3600
  --host 127.0.0.1 --port "$PORT"
)
[[ ${OVERLAP:-1} == 1 ]] || ARGS+=(--disable-overlap-schedule)
[[ ${RADIX:-0} == 1 ]] || ARGS+=(--disable-radix-cache)   # b118: RADIX=1 keeps the prefix cache (shared prompt KV)
ARGS+=("$@")
cd /tmp
{
  echo "# $(date -Is) b117 spec server (paged real target + DFLASH)"
  env | grep -E '^(SGLANG_|PYTHONPATH|RIG_)' | sort | sed 's/^/# env /'
  echo "# sglang imported from: $(cd /tmp && python -c 'import sglang, os; print(os.path.dirname(sglang.__file__))' 2>&1 | tail -1)"
  echo "# python -m sglang.launch_server ${ARGS[*]}"
} > "$LOG"
echo "log: $LOG"
exec python -m sglang.launch_server "${ARGS[@]}" >> "$LOG" 2>&1
