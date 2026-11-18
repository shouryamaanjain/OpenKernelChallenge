#!/usr/bin/env bash
# Decode / later-turn-prefill kernel census capture (rig-only, run on the host INSIDE rig/gpu_slot.sh).
#   run_census.sh TP NAME TREE MODEL_SUFFIX [extra sglang flags...]
# One server under nsys (--cuda-graph-trace=node, so kernels inside graph replays are visible), judge-like
# decode/prefill flags (no host KV tier, prefill graphs to 2,048 rows, swa ratio 0.15, min-free-slots-delay 12),
# then two nsys windows in the same server session:
#   c1: 1 conversation  x TURNS1 turns (first turn FIRST1 tokens, 753 new tokens per later turn, 220 output tokens)
#   c4: 4 conversations x TURNS4 turns (first turn FIRST4 tokens)
# -> research/b99/NAME-{c1,c4}.nsys-rep + .sqlite, NAME-server.log, NAME-load-*.out
set -uo pipefail
TP=$1; NAME=$2; TREE=$3; MS=$4; shift 4
RIG=/home/ubuntu/okc-work/serving/rig
D=/home/ubuntu/okc-work/serving/research/b99
CD=/work/serving/research/b99
SESS=b99$NAME
cd $RIG
echo "start $(date -u +%T) tp=$TP name=$NAME tree=$TREE model=$MS extra=$*"
./ctl.sh stop > /dev/null 2>&1
RIG_WRAP="nsys launch --session-new=$SESS -t cuda,nvtx --cuda-graph-trace=node" MODEL_SUFFIX=$MS NO_HICACHE=1 \
  PREFILL_GRAPH_MAX=2048 EXTRA_ENV="RIG_LOG_VERIFY_ATTN=1 ${XENV:-}" LOG=$CD/$NAME-server.log \
  nohup ./launch.sh $TP 5 $TREE --swa-full-tokens-ratio 0.15 --min-free-slots-delay 12 "$@" > $D/$NAME-launch.out 2>&1 &
sleep 40
./ctl.sh wait 30000 1500 || { echo "launch failed"; tail -5 $D/$NAME-server.log | cut -c1-300; ./ctl.sh stop > /dev/null 2>&1; exit 1; }
echo "ready $(date -u +%T); GPU MiB $(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | tr '\n' ' ')"
LOAD="python3 /work/serving/rig/agentic_load.py --url http://127.0.0.1:30000 --turn-tokens 753 --max-tokens 220 --timeout 900"
# warm-up (JIT builds, first graph replays), untraced
docker exec okc-serve $LOAD --conversations 4 --turns 2 --first-tokens ${FIRSTW:-20000} --seed 7 > $D/$NAME-load-warm.out 2>&1
echo "warm: $(tail -1 $D/$NAME-load-warm.out | cut -c1-200)"
for spec in "c1 1 ${TURNS1:-4} ${FIRST1:-74160} 11" "c4 4 ${TURNS4:-3} ${FIRST4:-50000} 13"; do
  set -- $spec; W=$1; CONVS=$2; TURNS=$3; FIRST=$4; SEED=$5
  docker exec okc-serve nsys start --session=$SESS -o $CD/$NAME-$W --force-overwrite=true --sample=none --cpuctxsw=none \
    || { echo "nsys start failed"; break; }
  docker exec okc-serve $LOAD --conversations $CONVS --turns $TURNS --first-tokens $FIRST --seed $SEED \
    --json $CD/$NAME-load-$W.json > $D/$NAME-load-$W.out 2>&1
  sleep 3
  docker exec okc-serve nsys stop --session=$SESS || echo "nsys stop failed"
  echo "$W: $(grep 'requests ok' $D/$NAME-load-$W.out | cut -c1-120)"
  grep -q "Traceback\|OutOfMemory" $D/$NAME-server.log && { echo "server error"; break; }
done
echo "verify attention plan lines: $(grep -c 'verify attention kernel' $D/$NAME-server.log)"
echo "tracebacks: $(grep -c Traceback $D/$NAME-server.log)"
./ctl.sh stop > /dev/null 2>&1
for W in c1 c4; do
  docker exec okc-serve bash -c "cd $CD && rm -f $NAME-$W.sqlite && nsys export --type=sqlite -o $NAME-$W.sqlite $NAME-$W.nsys-rep > /dev/null 2>&1; ls -la $NAME-$W.sqlite | cut -c20-100"
done
echo "done $(date -u +%T)"
