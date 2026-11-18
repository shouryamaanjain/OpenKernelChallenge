#!/usr/bin/env bash
# Queue 86: the D soak at HALF the judge's scale: 24,576-row passes as three staggered 8,192-row parts (the by-expert
# BF16 path at its own 8,192-row threshold, forced on without lending: model -e64b2 has 16 experts a rank), pull,
# no tier; 40 rounds x 2 conversations x 2 turns, first turns 15,000-60,000, memory of the four ranks after each round.
# Hypothesis: every round returns 4 of 4, no hang / exception; an OOM here is read against the card (the pass budget
# is 5.4 GiB a rank at these rows) and the memory log, not against the tree.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-dsoak6 KEEP=1 MODEL=-e64b2 KV=130000 PGM=640 FIRST1=30000 TURNS=1 RUNGS="1" CHUNK=24576 NO_HICACHE=1 RUNG_S=1200 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_SORT_BF16=1 RIG_BF16_RANDOM=1" \
  tests/judge_shape_repro.sh $T --max-prefill-tokens 24576 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull \
  > logs/shape-q9-dsoak6.out 2>&1
N=shape-snap-PL9q9-dsoak6; S=logs/$N/server.log; O=logs/shape-q9-dsoak6.out
mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' '; }
echo "memory after the warm-up rung: $(mem)" >> $O
for seed in $(seq 600 639); do
  t0=$(date +%s)
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 2 --turns 2 --first-tokens 15000-60000 \
    --turn-tokens 753 --max-tokens 48 --timeout 900 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
  rc=$?
  echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
  grep -aq "Traceback\|OutOfMemory" $S && break
  [[ $rc == 124 ]] && break
done
first=$(grep "round seed 609" $O | grep -o "MiB .*" | awk '{print $NF}'); last=$(grep "round seed" $O | tail -1 | grep -o "MiB .*" | awk '{print $NF}')
st "pl86 snap-PL9q9 layout D pass soak with headroom at HALF SCALE (24,576-row passes as three 8,192-row parts, by-expert BF16 path forced, no lending: model -e64b2; 40 rounds x 2 conversations x 2 turns, first turns 15,000-60,000): $(grep -c 'ok=4 failed=0' $O) of 40 rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); trims $(grep -ac 'rig: cache trim' $S); largest rank after round 10: ${first:-?} MiB, after the last round: ${last:-?} MiB; SP passes of 24,576 rows: $(grep -a 'Prefill batch' $S | grep -c '#new-token: 24576,'), other SP passes: $(grep -a 'Prefill batch' $S | grep -o '#new-token: [0-9]*' | awk '$2 >= 4096 && $2 != 24576' | wc -l)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl86 done"
