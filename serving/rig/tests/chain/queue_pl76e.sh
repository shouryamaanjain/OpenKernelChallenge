#!/usr/bin/env bash
# Queue 76b: pl76 at TP 1 (SP needs TP4/TP8, and four ranks at judge rows do not fit the card). The scheduler's host
# work between passes does not depend on the rank count: one rank, snap-PL9q9, model -e128b2, 32,768-token chunks
# (plain eager forward), the judge's token counts: rung A 1 x 74,160, rung B 32 x 74,160 first turns, one turn each.
# Hypothesis and kill as in queue_pl76.sh (gap + pre + post under 15 ms per pass at queue 31 kills H-pass).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
OUT=logs/shape-snap-PL9q9-sched4; mkdir -p $OUT; O=logs/shape-q9-sched4.out; : > $O
MODEL_SUFFIX=-e64 CHUNKED_PREFILL=32768 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=1300000 MEM_FRAC=0.5 NO_HICACHE=1 \
  LOG=/work/serving/rig/$OUT/server.log EXTRA_ENV="RIG_SCHED_TIME=1" \
  nohup ./launch.sh 1 5 /work/serving/snap-PL9q9 --max-prefill-tokens 32768 --min-free-slots-delay 12 --cuda-graph-max-bs-decode 32 > /dev/null 2>&1 &
sleep 40
./ctl.sh wait 30000 1500 >> $O 2>&1 || { st "pl76e launch failed: $(grep -m2 'Error\|OutOfMemory' $OUT/server.log | cut -c1-200)"; ./ctl.sh stop > /dev/null 2>&1; st "queue pl76e done"; exit 1; }
for c in 1 16; do
  t0=$(date +%s)
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations $c --turns 1 --first-tokens 74160 \
    --turn-tokens 753 --max-tokens 220 --timeout 900 --seed $((c + 7)) --json /work/serving/rig/$OUT/load-c$c.json > $OUT/load-c$c.out 2>&1
  echo "rung $c users: exit $? after $(( $(date +%s) - t0 ))s | $(grep 'requests ok' $OUT/load-c$c.out | cut -c1-80)" >> $O
done
S=$OUT/server.log
st "pl76e scheduler host time at judge token counts (TP 1, 32,768-token chunks, 1 and 16 x 74,160-token first turns): $(grep -c 'failed=0' $O) of 2 rungs clean; sched lines $(grep -ac 'rig: sched rows' $S); OOM $(grep -ac OutOfMemory $S); $(grep 'rung' $O | cut -c1-90 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl76e done"
