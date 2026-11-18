#!/usr/bin/env bash
# Queue 85: pl82's pass-heavy D soak with HEADROOM on the shared card and a memory log. pl83 died in its sixth round
# with the card full (four ranks at 19.3-19.9 GiB of 79.2: KV 200,000 left 2.7 GiB a rank for a 2.0 GiB pass bound
# plus the ratchet and non-torch memory). Here KV 80,000 (about 3.3 GiB a rank free), 4 conversations a round,
# first turns 5,000-25,000, 150 rounds, seeds 400-549; after every round the four ranks' GPU memory (MiB) is logged.
# Hypotheses: (a) every round returns 8 of 8 requests, no hang / exception / OOM; (b) NO GROWTH: the largest rank's
# memory after round 150 is within 0.3 GiB of its value after round 10 (a leak would show as a steady climb).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-dsoak5 KEEP=1 MODEL=-e128b2 KV=80000 PGM=640 FIRST1=20000 TURNS=1 RUNGS="1" CHUNK=9216 NO_HICACHE=1 RUNG_S=1200 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  > logs/shape-q9-dsoak5.out 2>&1
N=shape-snap-PL9q9-dsoak5; S=logs/$N/server.log; O=logs/shape-q9-dsoak5.out
mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' '; }
echo "memory after the warm-up rung: $(mem)" >> $O
for seed in $(seq 400 549); do
  t0=$(date +%s)
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 2 --first-tokens 5000-25000 \
    --turn-tokens 753 --max-tokens 48 --timeout 900 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
  rc=$?
  echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
  grep -aq "Traceback\|OutOfMemory" $S && break
  [[ $rc == 124 ]] && break
done
first=$(grep "round seed 409" $O | grep -o "MiB .*" | awk '{print $NF}'); last=$(grep "round seed" $O | tail -1 | grep -o "MiB .*" | awk '{print $NF}')
st "pl85 snap-PL9q9 layout D pass soak with headroom (150 rounds x 4 conversations x 2 turns, first turns 5,000-25,000, KV 80,000): $(grep -c 'ok=8 failed=0' $O) of 150 rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); trims $(grep -ac 'rig: cache trim' $S); largest rank after round 10: ${first:-?} MiB, after the last round: ${last:-?} MiB; SP passes of 9,216 rows: $(grep -a 'Prefill batch' $S | grep -c '#new-token: 9216,'), other SP passes: $(grep -a 'Prefill batch' $S | grep -o '#new-token: [0-9]*' | awk '$2 >= 4096 && $2 != 9216' | wc -l)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl85 done"
