#!/usr/bin/env bash
# Queue 87 (after pl86): decode-heavy soak of the likely Nov 20 candidate, layout D + TWO replica rows (rows act in
# decode calls of <= 1,024 tokens): snap-PL9q9, 9,216-row passes as three 3,072-row parts, lending + pull, no tier,
# KV 80,000. After a warm-up rung: 12 rounds x 4 conversations x 6 turns x 220 output tokens, first turns
# 5,000-20,000, a new seed per round (288 requests, ~63,000 decoded tokens), memory of the four ranks per round.
# Hypothesis: every round returns 24 of 24; no hang / exception / OOM; no memory growth.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl86 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-d2soak KEEP=1 MODEL=-e128b2 KV=80000 PGM=640 FIRST1=20000 TURNS=1 RUNGS="1" CHUNK=9216 NO_HICACHE=1 RUNG_S=1200 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_REPLICAS=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 2 > logs/shape-q9-d2soak.out 2>&1
N=shape-snap-PL9q9-d2soak; S=logs/$N/server.log; O=logs/shape-q9-d2soak.out
mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' '; }
echo "memory after the warm-up rung: $(mem)" >> $O
for seed in $(seq 700 711); do
  t0=$(date +%s)
  timeout 2400 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 6 --first-tokens 5000-20000 \
    --turn-tokens 753 --max-tokens 220 --timeout 1500 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
  rc=$?
  echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
  grep -aq "Traceback\|OutOfMemory" $S && break
  [[ $rc == 124 ]] && break
done
st "pl87 snap-PL9q9 layout D + TWO replica rows, decode-heavy soak (12 rounds x 4 conversations x 6 turns x 220 tokens): $(grep -c 'ok=24 failed=0' $O) of 12 rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); replica log: $(grep -ah 'rig: replica' $S | tail -1 | cut -c1-140); largest rank after round 1 / last: $(grep 'round seed 700' $O | awk '{print $NF}') / $(grep 'round seed' $O | tail -1 | awk '{print $NF}') MiB"
./ctl.sh stop > /dev/null 2>&1
st "queue pl87 done"
