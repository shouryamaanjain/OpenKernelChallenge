#!/usr/bin/env bash
# Queue 90 (b98, PL9q11 step 4b + 4c; run inside rig/gpu_slot.sh; was queue_pl96.sh until another builder took that
# name), snap-PL9q11a, layout D at the rig's scale (9,216-row passes as three staggered 3,072-row parts, lending + pull,
# no tier), -e128b2 with N(0, 0.02) BF16 experts:
#  b. the tree's OWN BF16 constants (no RIG_SORT_BF16_MIN / _BLOCK: by expert from 4,096 rows, 8,192-route blocks), so
#     that the changed regime itself (whole passes of 4,096-5,119 rows here) runs under load: 20 rounds x 4
#     conversations x 2 turns, first turns 4,000-14,000, seeds 800-819, KV 80,000, GPU MiB after every round.
#  c. two rungs with THREE replica rows (--layernorm-sp-expert-replicas 3), as pl80 (1 user x 13 turns, first turn
#     40,000; 4 users x 13 turns, first turn 9,000), the scaled thresholds of pl80 with by expert from 1,024 rows.
# Hypotheses: no hang / exception / OOM; memory flat over the rounds of b.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q11a
TAG=-q11own KEEP=1 MODEL=-e128b2 KV=80000 PGM=640 FIRST1=9000 TURNS=1 RUNGS="1" CHUNK=9216 NO_HICACHE=1 RUNG_S=1200 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  > logs/shape-q11-own.out 2>&1
N=shape-snap-PL9q11a-q11own; S=logs/$N/server.log; O=logs/shape-q11-own.out
mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' '; }
echo "memory after the warm-up rung: $(mem)" >> $O
for seed in $(seq 800 819); do
  t0=$(date +%s)
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 2 --first-tokens 4000-14000 \
    --turn-tokens 753 --max-tokens 48 --timeout 900 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
  rc=$?
  echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
  grep -aq "Traceback\|OutOfMemory" $S && break
  [[ $rc == 124 ]] && break
done
first=$(grep "round seed 804" $O | grep -o "MiB .*" | awk '{print $NF}'); last=$(grep "round seed" $O | tail -1 | grep -o "MiB .*" | awk '{print $NF}')
st "pl90-b snap-PL9q11a layout D soak with the tree's own BF16 constants (by expert from 4,096 rows; 20 rounds x 4 conversations x 2 turns, first turns 4,000-14,000): $(grep -c 'ok=8 failed=0' $O) of 20 rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); trims $(grep -ac 'rig: cache trim' $S); largest rank after round 5: ${first:-?} MiB, after the last round: ${last:-?} MiB; by-expert calls (rank 0) $(grep -ac 'rig: BF16 by expert' $S): rows $(grep -ah 'rig: BF16 by expert' $S | awk '{print $NF}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}' | cut -c1-300); SP passes by rows: $(grep -a 'Prefill batch' $S | grep -o '#new-token: [0-9]*' | awk '$2 >= 4096 {print $2}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}' | cut -c1-300)"
./ctl.sh stop > /dev/null 2>&1
TAG=-q11r3 MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=9000 TURNS=13 RUNGS="1 4" CHUNK=9216 NO_HICACHE=1 RUNG_S=2400 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_REPLICAS=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 3 > logs/shape-q11-r3.out 2>&1
S=logs/shape-snap-PL9q11a-q11r3/server.log; O=logs/shape-q11-r3.out
st "pl90-c snap-PL9q11a, layout D + THREE replica rows at the rig's scale (lending + pull, no tier), own gating: $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); trims $(grep -ac 'rig: cache trim' $S); $(grep 'GPU MiB per rank at ready' $O | cut -c1-80); replica fills $(grep -ac 'rig: replicas filled' $S); by-expert calls (rank 0) $(grep -ac 'rig: BF16 by expert' $S); pipelined passes by hand-overs: $(grep -ah 'rig: pipelined pass' $S | grep -o '[0-9]* hand-overs' | sort | uniq -c | sort -rn | head -4 | awk '{printf "%sx%s ", $1, $2}'); $(grep -ah 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-90); $(grep '^rung' $O | sed 's/ (first turn [0-9]*)//' | cut -c1-90 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl90 done"
