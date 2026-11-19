#!/usr/bin/env bash
# gpu-frontier measurement 1, TP1 part (run INSIDE rig/gpu_slot.sh): one judge rank's shapes (muse-L5-rank32: 16 q heads,
# 2 KV heads, 32 local experts; all 8 routes local, so the expert kernel does 8x a judge rank's routes), tree-cand26,
# judge-like decode / prefill flags (prefill graphs to 2,048 rows, no host KV tier), simulated acceptance 4.05, under
# nsys --cuda-graph-trace=node. One window: three 753-row later-turn passes (graph replay) + decode at B = 1, 4, 16 on
# 74,160-token cached contexts. Per-kernel durations of ONE process: valid (H100).
#   run_tp1.sh [TREE] [NAME]        -> research/b127/gpu-frontier/NAME.{nsys-rep,sqlite,log,client.out}
set -uo pipefail
T=${1:-/work/serving/research/b119/tree-cand26}; NAME=${2:-tp1a}
S=/home/ubuntu/okc-work/serving; RIG=$S/rig; D=$S/research/b127/gpu-frontier; CD=/work/serving/research/b127/gpu-frontier
SESS=gf$NAME
st() { echo "$(date -u +%T) gpu-frontier: $1" >> $S/research/b127/STATUS.md; }
cd $RIG
t0=$(date +%s)
./ctl.sh stop > /dev/null 2>&1
RIG_WRAP="nsys launch --session-new=$SESS -t cuda,nvtx --cuda-graph-trace=node" MODEL_SUFFIX=-rank32 NO_HICACHE=1 \
  PREFILL_GRAPH_MAX=2048 CHUNKED_PREFILL=16384 LOG=$CD/$NAME.log \
  nohup ./launch.sh 1 5 $T --swa-full-tokens-ratio 0.3 --min-free-slots-delay 12 > $D/$NAME-launch.out 2>&1 &
sleep 30
if ! ./ctl.sh wait 30000 600; then
  echo "launch failed"; tail -5 $D/$NAME.log | cut -c1-300; ./ctl.sh stop > /dev/null 2>&1; st "TP1 $NAME LAUNCH FAILED"; exit 1
fi
echo "ready after $(( $(date +%s) - t0 ))s; GPU MiB $(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | tr '\n' ' ')"
timeout 600 docker exec okc-serve python3 $CD/anat_client.py $SESS $CD/$NAME 74160 16 --later 753 --batches 1,4,16 --interleave 753 \
  > $D/$NAME-client.out 2>&1
rc=$?
tail -12 $D/$NAME-client.out | cut -c1-200
tb=$(grep -ac Traceback $D/$NAME.log)
./ctl.sh stop > /dev/null 2>&1
docker exec okc-serve bash -c "cd $CD && rm -f $NAME.sqlite && nsys export --type=sqlite -o $NAME.sqlite $NAME.nsys-rep > /dev/null 2>&1; ls -la $NAME.sqlite | cut -c20-100"
st "TP1 $NAME done: client exit $rc, tracebacks $tb, $(( $(date +%s) - t0 ))s"
echo "TP1 $NAME done $(date -u +%T)"
