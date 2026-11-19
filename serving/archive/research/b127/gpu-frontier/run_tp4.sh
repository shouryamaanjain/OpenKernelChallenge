#!/usr/bin/env bash
# gpu-frontier measurement 1, TP4 part (run INSIDE rig/gpu_slot.sh): 4 ranks of the 6-layer real-like model (-e128-real:
# 32 local experts a rank), the ladder's launch minus lending / pull / pipelined parts (the twin's GPU token cannot sit
# beside the pull's cross-rank waits; a 753-row pass would not lend anyway), ONE replica row, simulated acceptance,
# under nsys --cuda-graph-trace=node with the judge twin (RIG_TWIN, GPU token + NVTX range per segment) armed for
# passes of >= 700 rows. --layernorm-sp-min-tokens 700 and prefill graphs to 640 rows, so that:
#   a 600-row later-turn pass replays the replicated prefill graph (launch / collective COUNTS only: four processes
#   share the card, their durations are not speed measurements),
#   a 753-row later-turn pass runs sequence-parallel, eagerly, inside the twin (per-segment GPU times with every rank
#   alone on the GPU: valid; kernels per segment from the NVTX ranges),
#   decode at B = 1 and 16 replays the verify graph (COUNTS).
#   run_tp4.sh [TREE] [NAME]     -> research/b127/gpu-frontier/NAME/{trace.nsys-rep,trace.sqlite,rank*.jsonl,server.log,...}
set -uo pipefail
T=${1:-/work/serving/research/b119/tree-cand26}; NAME=${2:-tp4a}
S=/home/ubuntu/okc-work/serving; RIG=$S/rig; D=$S/research/b127/gpu-frontier/$NAME; CD=/work/serving/research/b127/gpu-frontier
CDN=$CD/$NAME
SESS=gf$NAME
st() { echo "$(date -u +%T) gpu-frontier: $1" >> $S/research/b127/STATUS.md; }
mkdir -p $D
cd $RIG
t0=$(date +%s)
./ctl.sh stop > /dev/null 2>&1
docker exec okc-serve rm -f /dev/shm/rig-twin.token /dev/shm/rig-twin.arrive
export RIG_LAZY=1
ENVB="RIG_TWIN=$CDN RIG_TWIN_NVTX=1 RIG_TWIN_MIN_ROWS=700 RIG_SEED_DRAFT=1 RIG_LOG_REPLICAS=1"
ACC_LEN=4.05 MODEL_SUFFIX=-e128-real LOAD_FORMAT=auto RIG_SHARE_EXPERTS=0 CHUNKED_PREFILL=9216 PREFILL_GRAPH_MAX=640 \
  MAX_TOTAL_TOKENS=100000 LOG=$CDN/server.log EXTRA_ENV="$ENVB" \
  RIG_WRAP="nsys launch --session-new=$SESS -t cuda,nvtx --cuda-graph-trace=node" \
  nohup ./launch.sh 4 6 $T --enable-layernorm-sp --layernorm-sp-min-tokens 700 --max-prefill-tokens 9216 \
  --cuda-graph-max-bs-decode 16 > $D/launch.out 2>&1 &
sleep 40
if ! ./ctl.sh wait 30000 480; then
  echo "launch failed"; tail -5 $D/server.log | cut -c1-300; ./ctl.sh stop > /dev/null 2>&1; st "TP4 $NAME LAUNCH FAILED"; exit 1
fi
echo "ready after $(( $(date +%s) - t0 ))s; GPU MiB $(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | tr '\n' ' ')"
timeout 720 docker exec okc-serve python3 $CD/anat_client.py $SESS $CDN/trace 2500 4 --ctx0 20000 --later 600,753 \
  --batches 1,4 --new 33 --warm-ctx 1000 > $D/client.out 2>&1
rc=$?
tail -12 $D/client.out | cut -c1-200
tb=$(grep -ac Traceback $D/server.log)
./ctl.sh stop > /dev/null 2>&1
docker exec okc-serve bash -c "cd $CDN && rm -f trace.sqlite && nsys export --type=sqlite -o trace.sqlite trace.nsys-rep > /dev/null 2>&1; ls -la trace.sqlite | cut -c20-100"
st "TP4 $NAME done: client exit $rc, tracebacks $tb, $(( $(date +%s) - t0 ))s"
echo "TP4 $NAME done $(date -u +%T)"
