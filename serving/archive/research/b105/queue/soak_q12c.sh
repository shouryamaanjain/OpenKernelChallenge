#!/usr/bin/env bash
# b105 (main thread, Nov 18 evening; run inside rig/gpu_slot.sh): LONG soak of the final Nov 20 tree, snap-PL9q12
# (patch 5192bda1), in the configuration most likely to run: layout D at the rig's scale (9,216-row passes as three
# staggered 3,072-row parts), lending + pull, THREE replica rows, the tree's own sync default ("rng") and pass bound,
# F1 active; -e128-real with a 60,000-token pool (the model and pool of the 3- and 4-row rungs: -e128b2 and -e128h64bl ran the card full with three rows), TP4.
# A warm-up rung, then ROUNDS rounds x 4 conversations x 3 turns x 160 output tokens (decode-heavy: replicas, F1 and
# the dropped broadcast act in decode), first turns 5,000-25,000, a new seed per round, memory of the four ranks
# after every round. Want: every round clean, 0 hung, 0 tracebacks, no growth. A rare hang is what this is for.
cd /home/ubuntu/okc-work/serving/rig
ROUNDS=${ROUNDS:-45}
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q12
TAG=-q12soakc KEEP=1 MODEL=-e128-real KV=60000 PGM=640 FIRST1=20000 TURNS=1 RUNGS="1" CHUNK=9216 NO_HICACHE=1 RUNG_S=1500 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_REPLICAS=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 3 > logs/shape-q12soakc.out 2>&1
N=shape-snap-PL9q12-q12soakc; S=logs/$N/server.log; O=logs/shape-q12soakc.out
st "b105-soakc-1 snap-PL9q12 start (layout D at rig scale, lending + pull, three replica rows): $(grep -o 'ready after [0-9]*s' $O | head -1) $(grep 'GPU MiB per rank at ready' $O | cut -c1-90); warm-up rung: $(grep '^rung' $O | cut -c1-90); tracebacks $(grep -ac Traceback $S)"
mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' '; }
echo "memory after the warm-up rung: $(mem)" >> $O
for seed in $(seq 2000 $((1999 + ROUNDS))); do
  t0=$(date +%s)
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 3 --first-tokens 5000-25000 \
    --turn-tokens 753 --max-tokens 160 --timeout 900 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
  rc=$?
  echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
  grep -aq "Traceback\|OutOfMemory" $S && break
  [[ $rc == 124 ]] && break
done
first=$(grep "round seed 2004" $O | grep -o "MiB .*" | awk '{print $NF}'); last=$(grep "round seed" $O | tail -1 | grep -o "MiB .*" | awk '{print $NF}')
st "b105-soakc-2 snap-PL9q12 LONG soak (three replica rows, lending + pull, three-part passes; $ROUNDS rounds x 4 conversations x 3 turns x 160 tokens): $(grep -c 'ok=12 failed=0' $O) of $ROUNDS rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); tracebacks $(grep -ac Traceback $S); trims $(grep -ac 'rig: cache trim' $S); largest rank after round 5: $first MiB, after the last round: $last MiB; verify steps logged $(grep -ac 'Decode batch' $S); lending $(grep -a 'rig: expert lending' $S | tail -1 | grep -o '{.*}' | cut -c1-90)"
./ctl.sh stop > /dev/null 2>&1
st "b105-soakc done"
