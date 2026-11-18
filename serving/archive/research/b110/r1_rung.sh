#!/usr/bin/env bash
# b110 (main thread, Nov 18 evening; run inside rig/gpu_slot.sh): ONE replica row on the final tree, the only row
# count of plan B that never ran on the rig (2, 3 and 4 did). snap-PL9q12 (patch 5192bda1), layout D at the rig's
# scale (9,216-row passes as three staggered 3,072-row parts), lending + pull, the tree's own sync default and pass
# bound, -e128-real with a 60,000-token pool, TP4. Rungs of 1 / 4 / 16 conversations x 4 turns x 220 tokens, then
# 6 soak rounds (4 conversations x 3 turns x 160 tokens, new seed each). Want: every request ok, 0 hung, 0 tracebacks,
# and the replica log lines showing the one row in use.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
export RIG_LAZY=1
T=/work/serving/snap-PL9q12
./ctl.sh stop > /dev/null 2>&1 || true
N=shape-snap-PL9q12-r1; O=logs/$N.out; S=logs/$N/server.log
LOAD_FORMAT=auto TAG=-r1 KEEP=1 MODEL=-e128-real KV=60000 PGM=640 FIRST1=12000 FIRST4=2500 TURNS=4 RUNGS="1 4 16" CHUNK=9216 NO_HICACHE=1 RUNG_S=2400 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_REPLICAS=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 1 > $O 2>&1
st "b110-r1-1 snap-PL9q12 ONE replica row, layout D at rig scale (9,216-row passes as 3 x 3,072), lending + pull, rungs 1/4/16 x 4 turns x 220: $(grep -c 'failed=0' $O) of 3 rungs clean; $(grep '^rung' $O | sed 's/ (first turn [0-9]*)//' | cut -c1-90 | tr '\n' ';') hung $(grep -c 'HUNG\|timed out' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); tracebacks $(grep -ac Traceback $S); replica log lines $(grep -aci 'replica' $S); $(grep -o 'ready after [0-9]*s' $O | head -1)"
mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' '; }
ok=0
for seed in 3000 3001 3002 3003 3004 3005; do
  t0=$(date +%s)
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 3 --first-tokens 5000-25000 \
    --turn-tokens 753 --max-tokens 160 --timeout 900 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
  rc=$?
  echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
  grep -q "ok=12 failed=0" logs/$N/load-s$seed.out && ok=$((ok + 1))
  grep -aq "Traceback\|OutOfMemory" $S && break
  [[ $rc == 124 ]] && break
done
st "b110-r1-2 snap-PL9q12 ONE replica row soak: $ok of 6 rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); tracebacks $(grep -ac Traceback $S); MiB per rank at the end: $(mem)"
./ctl.sh stop > /dev/null 2>&1
st "b110-r1 done"
