#!/usr/bin/env bash
# Decode-step anatomy capture (rig-only, run on the host).
#   run_anatomy.sh TREE
# One server (rank32 model, TP1, 5 layers, graphs on) under nsys with --cuda-graph-trace=node; two nsys windows
# in the same server session: (1) 1 conversation, (2) 4 concurrent conversations; ~9k-token first turns, 96
# output tokens per turn, several turns. Unlike tests/prof_decode.sh this does NOT run ctl.sh stop before
# launching (another job may hold the GPU lock: we queue on the lock instead) and uses its own port and session.
# -> decode_anatomy/{c1,c4}.nsys-rep + .sqlite, server.log, load-*.out
set -uo pipefail
TREE=${1:-/work/serving/snap-K}
RIG=/home/ubuntu/okc-work/serving/rig
D=$RIG/decode_anatomy_b
CD=/work/serving/rig/decode_anatomy_b
PORT=${PORT:-30123}
SESS=anat$$
cd $RIG
echo "start $(date -u +%T) tree=$TREE port=$PORT session=$SESS"
PORT=$PORT RIG_WRAP="nsys launch --session-new=$SESS -t cuda,nvtx --cuda-graph-trace=node" MODEL_SUFFIX=-rank32 \
  EXTRA_ENV="RIG_LOG_VERIFY_ATTN=1" LOG=$CD/server.log nohup ./launch.sh 1 5 $TREE > $D/launch.out 2>&1 &
# queue on the GPU lock: wait for our server to answer (ctl.sh wait's own liveness check sees other servers too)
t0=$(date +%s)
until docker exec okc-serve curl -sf -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; do
  sleep 10
  if ! pgrep -f "launch.sh 1 5 $TREE" > /dev/null && ! docker exec okc-serve pgrep -f "port $PORT" > /dev/null; then
    echo "launcher gone"; tail -5 $D/server.log | cut -c1-300; exit 1; fi
  (( $(date +%s) - t0 > 5400 )) && { echo "timeout waiting for lock/server"; exit 1; }
done
echo "ready $(date -u +%T) after $(( $(date +%s) - t0 ))s"
URL=http://127.0.0.1:$PORT
LOAD="python3 /work/serving/rig/agentic_load.py --url $URL --first-tokens 9000 --turn-tokens 800 --max-tokens 96"
# warm-up (JIT, graph first-replays), untraced
docker exec okc-serve $LOAD --conversations 4 --turns 2 --seed 7 > $D/load-warm.out 2>&1
tail -2 $D/load-warm.out | cut -c1-200
for spec in "c1 1 6 11" "c4 4 4 13"; do
  set -- $spec; NAME=$1; CONVS=$2; TURNS=$3; SEED=$4
  docker exec okc-serve nsys start --session=$SESS -o $CD/$NAME --force-overwrite=true --sample=none --cpuctxsw=none \
    || { echo "nsys start failed"; break; }
  docker exec okc-serve $LOAD --conversations $CONVS --turns $TURNS --seed $SEED --json $CD/load-$NAME.json > $D/load-$NAME.out 2>&1
  sleep 3
  docker exec okc-serve nsys stop --session=$SESS || echo "nsys stop failed"
  echo "$NAME: $(tail -3 $D/load-$NAME.out | cut -c1-200)"
done
echo "kernel path lines: $(grep -c 'verify attention kernel' $D/server.log)"
grep -o 'verify attention kernel: .*' $D/server.log | sort | uniq -c | cut -c1-200 | head -20
echo "experts JIT: $(grep -c muse_spark_nvfp4_experts $D/server.log) log lines"
echo "tracebacks: $(grep -c Traceback $D/server.log)"
./ctl.sh stop > /dev/null 2>&1
for NAME in c1 c4; do
  docker exec okc-serve bash -c "cd $CD && rm -f $NAME.sqlite && nsys export --type=sqlite -o $NAME.sqlite $NAME.nsys-rep > /dev/null 2>&1; ls -la $NAME.sqlite | cut -c20-90"
done
echo "done $(date -u +%T)"
