#!/usr/bin/env bash
# Launch a dummy-weight Muse Spark Open + DFlash2 SGLang server on the local H100,
# as close to the judge's launch line as one GPU allows.
#
#   launch.sh TP NLAYERS SGLANG_TREE [extra sglang flags...]
#
#   TP           tensor/expert parallel size (1, 2, 4, 8); all ranks share GPU 0
#   NLAYERS      target depth (>= 5: DFlash taps 5 distinct target layers);
#                models/muse-L$NLAYERS$MODEL_SUFFIX and models/dflash-L$NLAYERS must exist
#                (python3 make_models.py NLAYERS [--bf16 none|first|first-last])
#   SGLANG_TREE  "stock" (the image's /sgl-workspace/sglang), or the path of a checkout
#                (its python/ dir goes first on PYTHONPATH), e.g. /work/serving/sglang
#   extra flags  appended last, so they override the defaults below
#
# Env knobs (defaults: TP1 / TP>1):
#   PORT 30000   MODEL_SUFFIX -none (all-NVFP4 experts; "" = layer 0 BF16 like the real model)
#   ACC_LEN 4.05 ("" disables SGLANG_SIMULATE_ACC_LEN)   ACC_TOKEN_MODE fixed (or real-draft-token)
#   MEM_FRAC 0.85   HICACHE_GB 8 / 2   CHUNKED_PREFILL 8192 / 2048   PREFILL_GRAPH_MAX - / 512
#   MAX_TOTAL_TOKENS - / 100000   RIG_SHARE_EXPERTS 0 / 1   RIG_MPS 0 (1: run ranks as MPS clients,
#   start the daemon first with mps.sh start)   RIG_FORCE_CUSTOM_AR 0 (1: custom all-reduce instead
#   of NCCL between ranks; needs RIG_MPS=1)   RIG_MEMREPORT 0   EXTRA_ENV "K=V K=V"   NO_LOCK 0
#   LOG rig/logs/server-tp$TP-L$NLAYERS-<time>.log   LOAD_FORMAT dummy (auto: real loader for the
#   target, weights from RIG_DUMP_STATE=<dir> RIG_DUMP_SRC=<model dir> of an earlier dummy launch)
#
# Runs on the host (re-execs itself in the okc-serve container) or inside the container.
# Holds /work/.gpu.lock for the server's whole lifetime unless NO_LOCK=1. Stop with ctl.sh stop.
set -euo pipefail

if [[ ! -d /sgl-workspace ]]; then
  exec docker exec -i \
    -e PORT -e MODEL_SUFFIX -e ACC_LEN -e ACC_TOKEN_MODE -e HICACHE_GB -e MAX_TOTAL_TOKENS \
    -e MEM_FRAC -e NO_LOCK -e LOG -e CHUNKED_PREFILL -e PREFILL_GRAPH_MAX -e EXTRA_ENV -e RIG_LAZY \
    -e RIG_WRAP -e RIG_SHARE_EXPERTS -e RIG_MEMREPORT -e RIG_MPS -e RIG_FORCE_CUSTOM_AR -e NCCL_BUFFSIZE -e NCCL_MAX_NCHANNELS \
    -e LOAD_FORMAT -e RIG_DUMP_STATE -e RIG_DUMP_SRC -e NO_HICACHE \
    okc-serve bash /work/serving/rig/launch.sh "$@"
fi

if [[ $# -lt 3 ]]; then
  sed -n '2,25p' "$0"; exit 2
fi
TP=$1; NL=$2; TREE=$3; shift 3
RIG=/work/serving/rig
PORT=${PORT:-30000}
MODEL_SUFFIX=${MODEL_SUFFIX--none}
TARGET=$RIG/models/muse-L${NL}${MODEL_SUFFIX}
DRAFT=$RIG/models/dflash-L${NL}
[[ -f $TARGET/config.json && -f $DRAFT/config.json ]] || { echo "missing $TARGET or $DRAFT (run make_models.py)"; exit 2; }
mkdir -p $RIG/logs
LOG=${LOG:-$RIG/logs/server-tp${TP}-L${NL}${MODEL_SUFFIX}-$(date +%m%d-%H%M%S).log}

# --- which sglang tree ------------------------------------------------------------
if [[ $TREE == stock ]]; then
  SRC=/sgl-workspace/sglang/python
else
  SRC=$(realpath "$TREE")/python
  [[ -d $SRC/sglang ]] || { echo "no python/sglang under $TREE"; exit 2; }
  # A git checkout lacks the image's prebuilt Rust extensions (radix tree core etc.);
  # the shim serves them from the stock tree (patches cannot touch rust/ anyway).
  export RIG_STOCK_EXT_DIR=/sgl-workspace/sglang/python
fi
# rig/shim/sitecustomize.py holds the rig-only runtime shims (RIG_SHARED_GPU, RIG_SHARE_EXPERTS,
# RIG_FORCE_CUSTOM_AR, RIG_STOCK_EXT_DIR, RIG_MEMREPORT); inert unless those env vars are set.
export PYTHONPATH=$RIG/shim:$SRC${PYTHONPATH:+:$PYTHONPATH}

# --- environment ------------------------------------------------------------------
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_TIMEOUT_KEEP_ALIVE=1800
ACC_LEN=${ACC_LEN-4.05}
if [[ -n $ACC_LEN ]]; then
  export SGLANG_SIMULATE_ACC_LEN=$ACC_LEN
  export SGLANG_SIMULATE_ACC_TOKEN_MODE=${ACC_TOKEN_MODE:-fixed}
fi

if [[ $TP == 1 ]]; then
  HICACHE_GB=${HICACHE_GB:-8}; CHUNKED_PREFILL=${CHUNKED_PREFILL:-8192}
else
  # All ranks on GPU 0: gpu_id_step 0 + per-rank NCCL host ids (shim/sitecustomize.py).
  export RIG_SHARED_GPU=1
  export RIG_SHARE_EXPERTS=${RIG_SHARE_EXPERTS:-1}
  # Each rank sees the others as separate hosts (NET transport); shrink NCCL's per-comm
  # buffers so 8 ranks x several communicators fit next to each other on one GPU.
  export NCCL_BUFFSIZE=${NCCL_BUFFSIZE:-1048576} NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-2}
  # Muse defaults this on; its 0.9 GB/rank pre-carve does not fit 8 ranks on 80 GB.
  export SGLANG_ENABLE_GRAPH_POOL_PRECARVE=${SGLANG_ENABLE_GRAPH_POOL_PRECARVE:-0}
  HICACHE_GB=${HICACHE_GB:-2}; CHUNKED_PREFILL=${CHUNKED_PREFILL:-2048}
  PREFILL_GRAPH_MAX=${PREFILL_GRAPH_MAX:-512}; MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-100000}
fi
MEM_FRAC=${MEM_FRAC:-0.85}
if [[ ${RIG_MPS:-0} == 1 ]]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/rig-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/rig-mps/log
fi
for kv in ${EXTRA_ENV:-}; do export "$kv"; done
# RIG_LAZY=1: keep CUDA's lazy kernel loading in trees that ask for eager loading (they use setdefault). Eager loading
# costs 2.2 GB per rank process, which four ranks on one 80 GB card cannot spare beside 16,384-row passes; the loading
# mode changes no result.
[[ ${RIG_LAZY:-0} == 1 ]] && export CUDA_MODULE_LOADING=LAZY

# --- flags (judge's line, then rig deviations) ---------------------------------------
ARGS=(
  --model-path "$TARGET"
  --speculative-draft-model-path "$DRAFT"
  --tp-size "$TP" --ep-size "$TP"
  --quantization modelopt_fp4 --moe-runner-backend marlin
  --mem-fraction-static "$MEM_FRAC"
  --speculative-algorithm DFLASH --speculative-num-draft-tokens 8
  --speculative-draft-attention-backend fa4
  --mm-feature-transport cpu
  --chunked-prefill-size "$CHUNKED_PREFILL"
  --context-length 131072 --enable-cache-report --incremental-streaming-output
  --random-seed 1234 --max-running-requests 32 --cuda-graph-max-bs-decode 32
  --host 127.0.0.1 --port "$PORT"
)
# LOAD_FORMAT=dummy (default): random weights for target and drafter. LOAD_FORMAT=auto: the
# target goes through the real loader (needs weights in $TARGET, see RIG_DUMP_STATE in the shim).
if [[ ${LOAD_FORMAT:-dummy} == dummy ]]; then
  ARGS+=(--load-format dummy)
else
  ARGS+=(--load-format "$LOAD_FORMAT" --speculative-draft-load-format dummy)
fi
# NO_HICACHE=1 drops the judge's host KV tier (to measure what its write-through costs)
[[ ${NO_HICACHE:-0} == 1 ]] || ARGS+=(--enable-hierarchical-cache --hicache-size "$HICACHE_GB")
[[ $TP -gt 1 ]] && ARGS+=(--gpu-id-step 0)
[[ -n ${PREFILL_GRAPH_MAX:-} ]] && ARGS+=(--cuda-graph-max-bs-prefill "$PREFILL_GRAPH_MAX")
[[ -n ${MAX_TOTAL_TOKENS:-} ]] && ARGS+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
ARGS+=("$@")

cd /tmp  # keep the cwd's sglang/ dirs (e.g. /sgl-workspace/sglang) off sys.path[0]
{
  echo "# $(date -Is) tree=$SRC tp=$TP layers=$NL target=$TARGET"
  echo "# sglang imported from: $(python -c 'import sglang, os; print(os.path.dirname(sglang.__file__))' 2>&1 | tail -1)"
  env | grep -E '^(SGLANG_|NCCL_|PYTHONPATH|CUDA_|RIG_)' | sort | sed 's/^/# env /'
  echo "# python -m sglang.launch_server ${ARGS[*]}"
} | tee "$LOG"
echo "log: $LOG"

LOCK=()
[[ ${NO_LOCK:-0} == 1 ]] || LOCK=(flock /work/.gpu.lock)
# RIG_WRAP: optional command prefix, e.g. "nsys launch --session-new=rig -t cuda --cuda-graph-trace=node"
exec "${LOCK[@]}" ${RIG_WRAP:-} python -m sglang.launch_server "${ARGS[@]}" >> "$LOG" 2>&1
