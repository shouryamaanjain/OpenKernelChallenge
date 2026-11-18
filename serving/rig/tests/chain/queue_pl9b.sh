#!/usr/bin/env bash
# Pipelined SP passes, queue 9b (after pl8): tomorrow's tree snap-PL6b = PL5 + fixed-size parts cut where chunks of
# --layernorm-sp-pipeline-part-tokens would end (the last part what remains; a remainder under 4,096 rows joins the part
# before it; up to 8 parts) + layer-start ordering between the parts + one flat target view per pulled exchange + a
# pass the upstream split refuses runs unpipelined; no repeated load-time lines. 4 ranks, lazy loading.
# Every pair's synchronous side chunks at the part size, so the row partitions agree: bit-identical expected unless noted.
#   1. two parts, dummy, pull: 8,192-row chunks vs 16,384-row passes in 8,192-row parts
#   2. four parts, dummy, pull: 4,096-row chunks vs 16,384-row passes in 4,096-row parts
#   3. whole prompts in one pass, with a remainder part: 8,192-row chunks vs chunk 65,536 / parts of 8,192
#      (20,500 = 8,192 x 2 + 4,116; 30,000 = 8,192 x 3 + 5,424; 17,000 = 8,192 + 8,808: its 616-row remainder is
#      merged, so only that prompt's rows past 16,384 may differ)
#   4. four parts, real-like weights + lending, collectives on part streams: 2,048-row chunks vs 8,192-row passes
#   5. the same with the pull transport and the exact sum check
#   6. judge shape: lending + pipeline pull, 16,384-row passes in two parts; then (no lending) a 30,000-token first
#      turn as ONE pass of four parts
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL6b; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl8 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cat_diff() { docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$1-a $D/$2-b 2>&1 | grep -v "bit-identical" | tr '\n' ';' | cut -c1-520; }
facts() { grep -h "rig: pipelined pass\|rig: pipeline sum check\|SP pipeline" logs/$1/server-b.log | sed 's/.*rig: //; s/.*\] SP pipeline/SP pipeline/' | sort | uniq -c | sort -rn | head -${2:-3} | tr '\n' ';' | cut -c1-480; }
greedy() { grep 'greedy prefix' logs/$1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' '; }
bad() { echo "exceptions b $(grep -c 'Scheduler hit an exception' logs/$1/server-b.log), OOM b $(grep -c OutOfMemory logs/$1/server-b.log), gathers differing $(grep -c DIFFERS logs/$1/server-b.log), refused splits $(grep -c 'pass not split' logs/$1/server-b.log)"; }

TAG=-plS CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,33000 24 > logs/plS.out 2>&1
st "pl9-1 PL6b two parts, dummy, pull: $(cat_diff sppair-tp4-e128h64-plS sppair-tp4-e128h64-plS) | $(facts sppair-tp4-e128h64-plS) | greedy $(greedy plS)| $(bad sppair-tp4-e128h64-plS)"
TAG=-plT CHUNK=4096 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--max-prefill-tokens 4096" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,33000 24 > logs/plT.out 2>&1
st "pl9-2 PL6b FOUR parts, dummy, pull (4,096-row chunks vs 16,384-row passes): $(cat_diff sppair-tp4-e128h64-plT sppair-tp4-e128h64-plT) | $(facts sppair-tp4-e128h64-plT) | greedy $(greedy plT)| $(bad sppair-tp4-e128h64-plT)"
TAG=-plU REUSE_A=-plS CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 65536 --max-prefill-tokens 65536 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,33000 24 > logs/plU.out 2>&1
st "pl9-3a PL6b whole prompts as one pass (chunk 65,536, parts of 8,192; same prompts as 9-1; 2 x 16,500 is one 33,000-row pass of two sequences): $(cat_diff sppair-tp4-e128h64-plS sppair-tp4-e128h64-plU) | $(facts sppair-tp4-e128h64-plU) | greedy $(greedy plU)| $(bad sppair-tp4-e128h64-plU)"
TAG=-plX CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 65536 --max-prefill-tokens 65536 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 20500,30000,17000 24 > logs/plX.out 2>&1
st "pl9-3b PL6b remainder parts (20,500 and 30,000 bit-identical expected; 17,000: rows past 16,384 may differ, merged remainder): $(cat_diff sppair-tp4-e128h64-plX sppair-tp4-e128h64-plX) | $(facts sppair-tp4-e128h64-plX) | greedy $(greedy plX)| $(bad sppair-tp4-e128h64-plX)"
REAL="MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=2048 PGM=640"
PL8="--chunked-prefill-size 8192 --max-prefill-tokens 8192 --layernorm-sp-pipeline-part-tokens 2048"
env $REAL TAG=-plV EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" FLAGS_MORE_B="$PL8" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/plV.out 2>&1
st "pl9-4 PL6b four parts, real-like weights + lending, collectives on part streams (2,048-row chunks vs 8,192-row passes): $(cat_diff sppair-tp4-e128-real-plV sppair-tp4-e128-real-plV) | $(facts sppair-tp4-e128-real-plV) | lending b $(grep -h 'rig: expert lending' logs/sppair-tp4-e128-real-plV/server-b.log | tail -1 | sed 's/.*rig: //' | cut -c1-70) | greedy $(greedy plV)| $(bad sppair-tp4-e128-real-plV)"
env $REAL TAG=-plW REUSE_A=-plV EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" FLAGS_MORE_B="$PL8 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/plW.out 2>&1
L=logs/sppair-tp4-e128-real-plW/server-b.log
st "pl9-5 PL6b four parts, real-like weights + lending, pull, exact sum check: sum-check lines $(grep -c 'rig: pipeline sum check' $L), with a difference $(grep 'rig: pipeline sum check' $L | grep -vc ': 0 of'); $(facts sppair-tp4-e128-real-plW 4) | $(bad sppair-tp4-e128-real-plW)"
TAG=-two KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL6b-two.out 2>&1
st "pl9-6a PL6b judge shape, lending, 16,384-row passes in two parts: $(grep -c 'failed=0' logs/shape-PL6b-two.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL6b-two.out | sed 's/.*| //'); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL6b-two/server.log); $(grep -h 'rig: pipelined pass' logs/shape-snap-PL6b-two/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -2 | tr '\n' ';' | cut -c1-200) $(grep 'rung' logs/shape-PL6b-two.out | cut -c1-100 | tr '\n' ';')"
TAG=-whole RUNGS="1 4" FIRST1=30000 FIRST4=6000 TURNS=6 KV=50000 PGM=640 CHUNK=65536 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T \
  --max-prefill-tokens 65536 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL6b-whole.out 2>&1
st "pl9-6b PL6b judge shape, no lending, whole first turns as one pass (30,000 rows in four parts; 4 x 6,000 in three): $(grep -c 'failed=0' logs/shape-PL6b-whole.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL6b-whole.out | sed 's/.*| //'); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL6b-whole/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL6b-whole/server.log); $(grep -h 'rig: pipelined pass' logs/shape-snap-PL6b-whole/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -2 | tr '\n' ';' | cut -c1-200) $(grep 'rung\|prefill batch sizes' logs/shape-PL6b-whole.out | cut -c1-140 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl9 done"
