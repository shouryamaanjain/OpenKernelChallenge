#!/usr/bin/env bash
# Queue 36 (after pl35): snap-PL9q1 = PL9p + lending scratch of two weight rows (launcher accepts a bank of fewer
# rows than slots; device code identical by sass_cmp2.sh) + the pass bound excludes what no trim returns.
#   1. tree pair PL9p (a) against PL9q1 (b), real-like weights, lending forced, three 2,048-row parts per 6,144-row
#      pass, pull, plus a 900-row prompt (an eager replicated pass: the new bound start): bit-identical expected.
#   2. PL9q1 judge shape (40,000-token first turn, 6 turns, 52,000-token pool; lending + pull, two parts).
cd /home/ubuntu/okc-work/serving/rig
A=/work/serving/snap-PL9p; B=/work/serving/snap-PL9q1; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl35 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cmp() { docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$1-a $D/$1-b 2>&1 | tr '\n' ';' | cut -c1-420; }
env MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=6144 PGM=640 TAG=-q0 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_RS_SUM=1 RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048 RIG_LOG_TRIM=1" \
  FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 6144 --layernorm-sp-pipeline-part-tokens 2048 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $A $B 6200,12350,900 24 > logs/q0.out 2>&1
st "pl36-1 PL9p against PL9q1, real-like weights + forced lending, three 2,048-row parts + a 900-row eager pass (bit-identical expected): $(cmp sppair-tp4-e128-real-q0) | greedy $(grep 'greedy prefix' logs/q0.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| loans a $(grep -c 'rig: expert lending' logs/sppair-tp4-e128-real-q0/server-a.log) b $(grep -c 'rig: expert lending' logs/sppair-tp4-e128-real-q0/server-b.log); exceptions a/b $(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128-real-q0/server-a.log)/$(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128-real-q0/server-b.log), OOM b $(grep -c OutOfMemory logs/sppair-tp4-e128-real-q0/server-b.log); $(tail -2 logs/q0.out | tr '\n' ' ' | cut -c1-200)"
TAG=-q0 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh /work/serving/snap-PL9q1 --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9q1-q0.out 2>&1
S=logs/shape-snap-PL9q1-q0/server.log
st "pl36-2 PL9q1 judge shape (lending + pull, two 8,192-row parts): $(grep -c 'failed=0' logs/shape-PL9q1-q0.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep 'GPU MiB per rank at' logs/shape-PL9q1-q0.out | cut -c1-120); $(grep -h 'rig: expert lending' $S | tail -1 | cut -c1-140)"
# 3. The Nov 19 flag set on PL9p as far as the card holds it: three staggered 2,732-row parts per 8,196-row pass
#    (the card does not hold more than two parts at 16,384 rows), two decode replica rows, lending + pull, NO host KV tier (NO_HICACHE=1); pl35-1 is the same with the tier.
TAG=-s1n KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=8196 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024" tests/judge_shape_repro.sh /work/serving/snap-PL9p --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 2 > logs/shape-PL9p-s1n.out 2>&1
S=logs/shape-snap-PL9p-s1n/server.log
st "pl36-3 PL9p judge shape, three staggered 2,732-row parts per 8,196-row pass + two replica rows + lending + pull, no host tier: $(grep -c 'failed=0' logs/shape-PL9p-s1n.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep 'GPU MiB per rank at' logs/shape-PL9p-s1n.out | cut -c1-120)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl36 done"
