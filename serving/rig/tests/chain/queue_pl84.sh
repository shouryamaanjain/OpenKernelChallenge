#!/usr/bin/env bash
# Queue 84 (after pl83; pl82 with 200 rounds, seeds 100-299: ~2,800 SP passes of tonight's flag structure): pass-heavy soak of layout D (tonight's flag structure, no replica rows) at the rig's scale:
# snap-PL9q9, 9,216-row passes as three staggered 3,072-row parts, lending + pull, no tier. After a 1-conversation
# warm-up rung: 6 rounds of 6 concurrent conversations of TWO turns with first turns drawn from 5,000-30,000 tokens,
# a new seed per round (no prefix-cache hits): ~36 first turns = ~70 SP passes of one, two and three parts with
# mixed tails and riders.
# Hypothesis: every round returns 12 of 12 requests; no hang, exception, timeout or OOM.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl83 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-dsoak4 KEEP=1 MODEL=-e128b2 KV=200000 PGM=640 FIRST1=20000 TURNS=1 RUNGS="1" CHUNK=9216 NO_HICACHE=1 RUNG_S=1200 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  --cuda-graph-max-bs-decode 8 > logs/shape-q9-dsoak4.out 2>&1
N=shape-snap-PL9q9-dsoak4; S=logs/$N/server.log; O=logs/shape-q9-dsoak4.out
for seed in $(seq 100 299); do
  t0=$(date +%s)
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 6 --turns 2 --first-tokens 5000-30000 \
    --turn-tokens 753 --max-tokens 48 --timeout 900 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
  rc=$?
  echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60)" >> $O
  grep -aq "Traceback\|OutOfMemory" $S && break
  [[ $rc == 124 ]] && break
done
st "pl84 snap-PL9q9 layout D pass soak (200 rounds x 6 conversations x 2 turns, first turns 5,000-30,000, new seed per round): $(grep -c 'ok=12 failed=0' $O) of 200 rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); trims $(grep -ac 'rig: cache trim' $S); pipelined passes by hand-overs: $(grep -a 'rig: pipelined pass' $S | grep -o '[0-9]* hand-overs' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}' | cut -c1-200); SP pass rows: $(grep -a 'Prefill batch' $S | grep -o '#new-token: [0-9]*' | awk '$2 >= 4096 {print $2}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}' | cut -c1-500)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl84 done"
