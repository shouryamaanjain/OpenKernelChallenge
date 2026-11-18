#!/usr/bin/env bash
# Call-site capture (rig-only, run INSIDE rig/gpu_slot.sh): one TP1 server under nsys with Python backtraces at
# every CUDA API call (--python-backtrace=cuda needs CPU sampling, so timings here are perturbed: use run_census.sh's
# traces for times). One conversation of TURNS turns -> research/b99/NAME.nsys-rep + .sqlite
#   run_pybt.sh NAME TREE MODEL_SUFFIX [extra sglang flags...]
set -uo pipefail
NAME=$1; TREE=$2; MS=$3; shift 3
RIG=/home/ubuntu/okc-work/serving/rig
D=/home/ubuntu/okc-work/serving/research/b99
CD=/work/serving/research/b99
SESS=b99$NAME
cd $RIG
echo "start $(date -u +%T) name=$NAME tree=$TREE model=$MS extra=$*"
./ctl.sh stop > /dev/null 2>&1
RIG_WRAP="nsys launch --session-new=$SESS -t cuda,nvtx --python-backtrace=cuda --cuda-graph-trace=node" \
  MODEL_SUFFIX=$MS NO_HICACHE=1 PREFILL_GRAPH_MAX=2048 LOG=$CD/$NAME-server.log \
  nohup ./launch.sh 1 5 $TREE --swa-full-tokens-ratio 0.15 --min-free-slots-delay 12 "$@" > $D/$NAME-launch.out 2>&1 &
sleep 40
./ctl.sh wait 30000 1500 || { echo "launch failed"; tail -5 $D/$NAME-server.log | cut -c1-300; ./ctl.sh stop > /dev/null 2>&1; exit 1; }
LOAD="python3 /work/serving/rig/agentic_load.py --url http://127.0.0.1:30000 --turn-tokens 753 --max-tokens 220 --timeout 900"
docker exec okc-serve $LOAD --conversations 2 --turns 2 --first-tokens 8000 --seed 7 > $D/$NAME-load-warm.out 2>&1
docker exec okc-serve nsys start --session=$SESS -o $CD/$NAME --force-overwrite=true --sample=process-tree --cpuctxsw=none \
  || echo "nsys start failed"
docker exec okc-serve $LOAD --conversations ${CONVS:-1} --turns ${TURNS:-2} --first-tokens 12000 --seed 11 > $D/$NAME-load.out 2>&1
sleep 3
docker exec okc-serve nsys stop --session=$SESS || echo "nsys stop failed"
echo "load: $(grep 'requests ok' $D/$NAME-load.out | cut -c1-120)"
./ctl.sh stop > /dev/null 2>&1
docker exec okc-serve bash -c "cd $CD && rm -f $NAME.sqlite && nsys export --type=sqlite -o $NAME.sqlite $NAME.nsys-rep > /dev/null 2>&1; ls -la $NAME.sqlite | cut -c20-100"
echo "done $(date -u +%T)"
