#!/usr/bin/env bash
# Queue 37 (after pl36): snap-PL9q3 = PL9q1 + a pass that stays one part is cut in half (pipeline_cuts), so that
# mid-size passes (later-turn batches of 4-9K rows at 32 users, a first turn's remainder) hide their exchanges too.
#   1. tree pair PL9p (a: 2,048-row chunks, no pipelining) against PL9q3 (b: 4,096-row passes, each cut in two
#      2,048-row halves), real-like weights, lending forced on both sides, passes lined up (4,152 = 4,096 + 56,
#      8,248 = 2 x 4,096 + 56), trims forced on b: bit-identical expected.
#   2. PL9q3 judge shape (40,000-token first turn, 6 turns, 52,000-token pool; lending + pull, 8,192-row parts in
#      16,384-row passes; remainders and later-turn batches of 4,096+ rows now run as halves).
#   3. PL9q3 soak, varied rungs, 8,196-row passes as three 2,732-row parts (the Nov 19 layout at the size the card
#      holds) with halves for what is left.
cd /home/ubuntu/okc-work/serving/rig
A=/work/serving/snap-PL9p; B=/work/serving/snap-PL9q3; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl38 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cmp() { docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$1-a $D/$1-b 2>&1 | tr '\n' ';' | cut -c1-420; }
env MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=2048 PGM=640 TAG=-q2 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" \
  FLAGS_MORE_B="--chunked-prefill-size 4096 --max-prefill-tokens 4096 --layernorm-sp-pipeline-part-tokens 6144 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $A $B 4152,8248 24 > logs/q2.out 2>&1
st "pl37-1 PL9p chunks against PL9q3 halves, real-like weights + forced lending, passes lined up, trims forced on b (bit-identical expected): $(cmp sppair-tp4-e128-real-q2) | greedy $(grep 'greedy prefix' logs/q2.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| pipelined-pass lines b $(grep -c 'pipelined pass' logs/sppair-tp4-e128-real-q2/server-b.log); exceptions a/b $(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128-real-q2/server-a.log)/$(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128-real-q2/server-b.log), OOM b $(grep -c OutOfMemory logs/sppair-tp4-e128-real-q2/server-b.log); $(tail -2 logs/q2.out | tr '\n' ' ' | cut -c1-200)"
TAG=-q2 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $B --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9q3-q2.out 2>&1
S=logs/shape-snap-PL9q3-q2/server.log
st "pl37-2 PL9q3 judge shape (lending + pull, 8,192-row parts, halves for one-part passes): $(grep -c 'failed=0' logs/shape-PL9q3-q2.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); pipelined-pass lines $(grep -c 'pipelined pass' $S); $(grep 'GPU MiB per rank at' logs/shape-PL9q3-q2.out | cut -c1-110); $(grep '^rung' logs/shape-PL9q3-q2.out | cut -c1-90 | tr '\n' ';'); $(grep -h 'rig: unreleasable' $S | tail -1 | cut -c1-120)"
PLAN="1:58000:6:753:0 4:10000:13:753:0 2:30000:13:753:0 4:9000-11000:13:753:1" KV=70000 CHUNK=8196 RUNG_S=1500 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_MIN_PART_TOKENS=2048" \
  tests/varied_mem.sh $B k9 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull > logs/varied-PL9q3-k9.out 2>&1
S=logs/varied-snap-PL9q3-k9/server.log; O=logs/varied-PL9q3-k9.out
st "pl37-3 PL9q3 soak, three 2,732-row parts per 8,196-row pass + halves, lending + pull: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); hung $(grep -c 'HUNG\|exit 124' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep '^rung' $O | sed 's/^rung //' | cut -c1-90 | tr '\n' ';' | cut -c1-400)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl37 done"
