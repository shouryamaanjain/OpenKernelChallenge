#!/usr/bin/env bash
# Queue 95 (PL9q11 step 4a; run inside rig/gpu_slot.sh): pl85's layout-D soak with the PL9q11 tree. snap-PL9q11a under
# its own gating (lending flag) on -e128b2, 9,216-row passes as three staggered 3,072-row parts, lending + pull, no
# tier, no replica rows; the rig's scaled thresholds as pl85 (RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024
# RIG_SORT_BF16_BLOCK=2048) with the BF16 by-expert threshold scaled from the tree's new 4,096 like pl85's from 8,192
# (RIG_SORT_BF16_MIN=1024); RIG_LOG_SORTED=1 logs every by-expert call's rows on rank 0. KV 80,000, 30 rounds x 4
# conversations x 2 turns, first turns 5,000-25,000, seeds 700-729, four ranks' GPU MiB after every round.
# Hypotheses: (a) every round 8 of 8 requests, no hang / exception / OOM; (b) no growth: the largest rank after the last
# round within 0.3 GiB of its value after round 10.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q11a
TAG=-q11soak KEEP=1 MODEL=-e128b2 KV=80000 PGM=640 FIRST1=20000 TURNS=1 RUNGS="1" CHUNK=9216 NO_HICACHE=1 RUNG_S=1200 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  > logs/shape-q11-dsoak.out 2>&1
N=shape-snap-PL9q11a-q11soak; S=logs/$N/server.log; O=logs/shape-q11-dsoak.out
mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' '; }
echo "memory after the warm-up rung: $(mem)" >> $O
for seed in $(seq 700 729); do
  t0=$(date +%s)
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 2 --first-tokens 5000-25000 \
    --turn-tokens 753 --max-tokens 48 --timeout 900 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
  rc=$?
  echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
  grep -aq "Traceback\|OutOfMemory" $S && break
  [[ $rc == 124 ]] && break
done
first=$(grep "round seed 709" $O | grep -o "MiB .*" | awk '{print $NF}'); last=$(grep "round seed" $O | tail -1 | grep -o "MiB .*" | awk '{print $NF}')
st "pl95 snap-PL9q11a layout D pass soak (as pl85: 30 rounds x 4 conversations x 2 turns, first turns 5,000-25,000, KV 80,000; BF16 by expert from the scaled 1,024 rows): $(grep -c 'ok=8 failed=0' $O) of 30 rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); trims $(grep -ac 'rig: cache trim' $S); $(grep 'GPU MiB per rank at ready' $O | cut -c1-80); largest rank after round 10: ${first:-?} MiB, after the last round: ${last:-?} MiB; SP passes of 9,216 rows: $(grep -a 'Prefill batch' $S | grep -c '#new-token: 9216,'), other SP passes: $(grep -a 'Prefill batch' $S | grep -o '#new-token: [0-9]*' | awk '$2 >= 4096 && $2 != 9216' | wc -l); by-expert calls (rank 0) $(grep -ac 'rig: BF16 by expert' $S), rows $(grep -ah 'rig: BF16 by expert' $S | awk '{print $NF}' | sort -n | awk 'NR==1{lo=$1} {hi=$1} END {print lo".."hi}'); pipelined passes by hand-overs: $(grep -ah 'rig: pipelined pass' $S | grep -o '[0-9]* hand-overs' | sort | uniq -c | sort -rn | head -3 | awk '{printf "%sx%s ", $1, $2}')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl95 done"
