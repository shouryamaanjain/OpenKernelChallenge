#!/usr/bin/env bash
# gpu-frontier (Nov 20): verify-step anatomy at block 8 v 16 on one judge rank's shapes (TP1, muse-L5-rank32, dummy,
# simulated acceptance 4.05), tree-cand31 unchanged, nsys --cuda-graph-trace=node; decode at B = 1, 4, 16, 32 on
# 20,000-token cached contexts. Run INSIDE rig/gpu_slot.sh.   run_blk.sh BLOCK NAME [TREE]
set -uo pipefail
BLK=$1; NAME=$2; T=${3:-/work/serving/research/b125/q31/tree-cand31}
S=/home/ubuntu/okc-work/serving; RIG=$S/rig; D=$S/research/b130/gpu-frontier; CD=/work/serving/research/b130/gpu-frontier
SESS=gf$NAME
cd $RIG
t0=$(date +%s)
./ctl.sh stop > /dev/null 2>&1
RIG_WRAP="nsys launch --session-new=$SESS -t cuda,nvtx --cuda-graph-trace=node" MODEL_SUFFIX=-rank32 NO_HICACHE=1 \
  PREFILL_GRAPH_MAX=2048 CHUNKED_PREFILL=16384 LOG=$CD/$NAME.log \
  nohup ./launch.sh 1 5 $T --swa-full-tokens-ratio 0.8 --min-free-slots-delay 12 --speculative-num-draft-tokens $BLK \
  > $D/$NAME-launch.out 2>&1 &
sleep 25
if ! ./ctl.sh wait 30000 240; then echo "launch failed"; tail -5 $D/$NAME.log | cut -c1-300; ./ctl.sh stop > /dev/null 2>&1; exit 1; fi
echo "ready after $(( $(date +%s) - t0 ))s; block in log: $(grep -o "speculative_num_draft_tokens': [0-9]*" $D/$NAME.log | head -1)"
timeout 200 docker exec okc-serve python3 /work/serving/research/b127/gpu-frontier/anat_client.py $SESS $CD/$NAME 20000 32 \
  --later "" --batches 1,4,16,32 --new 49 --warm-ctx 500 > $D/$NAME-client.out 2>&1
echo "client exit $?"; tail -6 $D/$NAME-client.out | cut -c1-160
./ctl.sh stop > /dev/null 2>&1
docker exec okc-serve bash -c "cd $CD && rm -f $NAME.sqlite && nsys export --type=sqlite -o $NAME.sqlite $NAME.nsys-rep > /dev/null 2>&1; ls -la $NAME.sqlite | cut -c20-100"
echo "$NAME done $(date -u +%T) after $(( $(date +%s) - t0 ))s"
