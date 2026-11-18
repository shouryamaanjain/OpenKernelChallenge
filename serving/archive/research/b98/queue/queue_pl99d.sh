#!/usr/bin/env bash
# b98 queue 99d (PL9q11d = patch a31dce96, snap-PL9q11d; run inside rig/gpu_slot.sh): SHORT function soak of the final tree,
# tonight's structure at the rig's scale: -e128b2 (32 experts a rank, BF16 experts in layers 0 and 4, N(0, 0.02) at their
# first by-expert call), TP4, 9,216-row passes as three staggered 3,072-row parts, lending + pull, TWO replica rows, no
# tier; scaled thresholds as pl85 (by expert from the scaled 1,024 rows); the tree's pass bound (160 KiB a row, per row,
# unscaled); RIG_LOG_TRIM=1. Warm caches. A warm-up rung (1 user, 20,000 tokens), then 15 rounds x 4 conversations x 2
# turns, first turns 5,000-25,000, seeds 1000-1014, KV 80,000, the four ranks' GPU MiB after every round.
# Want: 15 / 15 rounds, 0 tracebacks, no growth, the trim count at the new bound.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q11d
TAG=-q11d KEEP=1 MODEL=-e128b2 KV=80000 PGM=640 FIRST1=20000 TURNS=1 RUNGS="1" CHUNK=9216 NO_HICACHE=1 RUNG_S=1500 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_REPLICAS=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 2 > logs/shape-q11d.out 2>&1
N=shape-snap-PL9q11d-q11d; S=logs/$N/server.log; O=logs/shape-q11d.out
st "pl99d-1 [b98] snap-PL9q11d (bound 160 KiB a row) start, layout D + two replica rows, lending + pull: $(grep -o 'ready after [0-9]*s' $O | head -1) $(grep 'GPU MiB per rank at ready' $O | cut -c1-90); warm-up rung: $(grep '^rung' $O | cut -c1-90); tracebacks $(grep -ac Traceback $S)"
mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' '; }
echo "memory after the warm-up rung: $(mem)" >> $O
for seed in $(seq 1000 1014); do
  t0=$(date +%s)
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 2 --first-tokens 5000-25000 \
    --turn-tokens 753 --max-tokens 48 --timeout 900 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
  rc=$?
  echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
  grep -aq "Traceback\|OutOfMemory" $S && break
  [[ $rc == 124 ]] && break
done
first=$(grep "round seed 1004" $O | grep -o "MiB .*" | awk '{print $NF}'); last=$(grep "round seed" $O | tail -1 | grep -o "MiB .*" | awk '{print $NF}')
st "pl99d-2 [b98] snap-PL9q11d (bound 160 KiB a row) layout D + two replica rows soak (15 rounds x 4 conversations x 2 turns, first turns 5,000-25,000, KV 80,000): $(grep -c 'ok=8 failed=0' $O) of 15 rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); tracebacks $(grep -ac Traceback $S); trims $(grep -ac 'rig: cache trim' $S); largest rank after round 5: ${first:-?} MiB, after the last round: ${last:-?} MiB; smallest / largest rank over all rounds: $(grep 'round seed' $O | grep -o 'MiB .*' | awk '{print $2; print $NF}' | sort -n | sed -n '1p;$p' | tr '\n' ' ')MiB; SP passes of 9,216 rows: $(grep -a 'Prefill batch' $S | grep -c '#new-token: 9216,'), other SP passes: $(grep -a 'Prefill batch' $S | grep -o '#new-token: [0-9]*' | awk '$2 >= 4096 && $2 != 9216' | wc -l); by-expert calls (rank 0) $(grep -ac 'rig: BF16 by expert' $S); replica fills $(grep -ac 'rig: replicas filled' $S); pipelined passes by hand-overs: $(grep -ah 'rig: pipelined pass' $S | grep -o '[0-9]* hand-overs' | sort | uniq -c | sort -rn | head -3 | awk '{printf "%sx%s ", $1, $2}'); $(grep -ah 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-90)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl99d [b98] done"
