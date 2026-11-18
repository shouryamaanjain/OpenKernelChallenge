#!/usr/bin/env bash
# Judge twin run: a 4-rank dummy server on the one H100 (each rank has one judge rank's shapes: 32 experts, 16 heads)
# with the shim's GPU token and segment log (RIG_TWIN) and recorded real routing (RIG_TWIN_ROUTES; BASE 0 = judge
# ranks 0-3, BASE 128 = judge ranks 4-7), one or more long prompts, then the report. Eight ranks do not fit the card
# while loading (about 10 GB per rank).
#   twin_run.sh TREE TAG [server flags...]     env: BASE (0) TP (4) LAYERS (5) MODEL (-e128h64) PROMPTS ("20000")
#                                                   KV (45000) PGM (256) CHUNK (16384) ROUTES (recorded prompt routing)
# e.g. BASE=128 twin_run.sh /work/serving/snap-X13 x13-sp-b --enable-layernorm-sp
set -uo pipefail
T=$1; TAG=$2; shift 2
cd /home/ubuntu/okc-work/serving/rig
D=logs/twin-$TAG; rm -rf $D; mkdir -p $D
docker exec okc-serve rm -f /dev/shm/rig-twin.token /dev/shm/rig-twin.arrive
./ctl.sh stop > /dev/null 2>&1 || true
( nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,utilization.gpu,memory.used --format=csv,noheader -lms 200 > $D/smi.csv 2>&1 & echo $! > $D/smi.pid )
MODEL_SUFFIX=${MODEL:--e128h64} CHUNKED_PREFILL=${CHUNK:-16384} PREFILL_GRAPH_MAX=${PGM:-256} MAX_TOTAL_TOKENS=${KV:-45000} \
  RIG_LAZY=${LAZY:-1} LOG=/work/serving/rig/$D/server.log RIG_WRAP="${WRAP:-}" \
  EXTRA_ENV="RIG_TWIN_NVTX=${NSYS:-0} RIG_TWIN_ROUTE_BASE=${BASE:-0} RIG_TWIN_EXPERTS=128 RIG_TWIN=/work/serving/rig/$D RIG_TWIN_ROUTES=${ROUTES:-/work/serving/rig/real/analysis/routes_prompt_night1.npy} ${EXTRA_ENV:-}" \
  nohup ./launch.sh ${TP:-4} ${LAYERS:-5} $T --cuda-graph-max-bs-decode 2 "$@" > /dev/null 2>&1 &
# NSYS=1: trace the prompts with Nsight Systems (kernels + the twin's NVTX range per segment) -> $D/trace.sqlite
./ctl.sh wait 30000 ${READY_S:-1500} || { echo "launch failed"; grep -m3 "Error\|OutOfMemory" $D/server.log | cut -c1-300; kill $(cat $D/smi.pid); exit 1; }
echo "ready; GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
[[ ${NSYS:-0} == 1 ]] && docker exec okc-serve nsys start --session=twin -o /work/serving/rig/$D/trace --force-overwrite=true 2>&1 | tail -1
# PYSPY=<seconds>: sample rank 0's Python stacks (on-CPU only) while the prompts run -> $D/pyspy-rank0.txt (raw)
if [[ -n ${PYSPY:-} ]]; then
  pid=$(pgrep -f "sglang::scheduler_TP0" | head -1)
  (sudo -n /home/ubuntu/.local/bin/py-spy record --pid $pid -d $PYSPY -r 500 -f raw -o $D/pyspy-rank0.txt > $D/pyspy.log 2>&1 &)
fi
i=0
for n in ${PROMPTS:-20000}; do
  i=$((i + 1))  # a seed per prompt: different text, so no prefix of an earlier prompt is reused
  timeout 1200 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 1 --turns 1 --first-tokens $n \
    --max-tokens 8 --seed $i 2>&1 | tail -2 | cut -c1-200
done
if [[ ${NSYS:-0} == 1 ]]; then
  docker exec okc-serve nsys stop --session=twin 2>&1 | tail -1
  docker exec okc-serve nsys export -t sqlite -o /work/serving/rig/$D/trace.sqlite --force-overwrite=true /work/serving/rig/$D/trace.nsys-rep 2>&1 | tail -1
fi
./ctl.sh stop > /dev/null 2>&1 || true
kill $(cat $D/smi.pid) 2> /dev/null
grep -c "Traceback" $D/server.log
python3 analysis/twin_report.py $D --layers ${LAYERS:-5}
