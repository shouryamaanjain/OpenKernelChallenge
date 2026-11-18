#!/usr/bin/env bash
# Pipelined SP passes, bring-up queue 1 (tree snap-PL1 on both sides: side a = synchronous 8,192-row chunks, side b =
# 16,384-row passes run as two pipelined 8,192-row halves). 4 ranks, prefill graphs to 640 rows, lazy loading.
#   1. dummy, collectives on the parts' streams, with the path log            (bit-identical expected)
#   2. negative control: the first half reads the whole pass's keys            (must differ)
#   3. dummy, exchanges over CUDA IPC (pull transport), with the check        (bit-identical: dummy experts give zeros)
#   4. real-like weights, lending on, collectives on the parts' streams       (bit-identical expected)
#   5. real-like weights, lending on, pull transport, with the check          (sum order: rounding-level differences)
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL1; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
export RIG_LAZY=1
PL="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-min-tokens 16384"
cat_diff() { docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$1-a $D/$2-b 2>&1 | grep -v "bit-identical" | tr '\n' ';' | cut -c1-420; }
facts() { grep -h "rig: pipelined pass\|rig: pipeline check\|RIG_PIPELINE_BREAK" logs/$1/server-b.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -${2:-3} | tr '\n' ';' | cut -c1-400; }
tb() { echo "tracebacks b $(grep -c Traceback logs/$1/server-b.log)"; }

TAG=-plA CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE_B="$PL" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,33000 24 > logs/plA.out 2>&1
st "1 dummy, collectives on part streams: $(cat_diff sppair-tp4-e128h64-plA sppair-tp4-e128h64-plA) | $(facts sppair-tp4-e128h64-plA) $(tb sppair-tp4-e128h64-plA) | $(grep -c 'greedy prefix: 24/24' logs/plA.out) of 2 prompts greedy-equal"
TAG=-plB REUSE_A=-plA CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_BREAK=seqlens" FLAGS_MORE_B="$PL" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,33000 24 > logs/plB.out 2>&1
st "2 NEGATIVE CONTROL (first half reads the whole pass's keys; must differ): $(cat_diff sppair-tp4-e128h64-plA sppair-tp4-e128h64-plB) | $(tb sppair-tp4-e128h64-plB)"
TAG=-plC REUSE_A=-plA CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE_B="$PL --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,33000 24 > logs/plC.out 2>&1
st "3 dummy, pull transport: $(cat_diff sppair-tp4-e128h64-plA sppair-tp4-e128h64-plC) | $(facts sppair-tp4-e128h64-plC 5) $(tb sppair-tp4-e128h64-plC) | $(grep -c 'greedy prefix: 24/24' logs/plC.out) of 2 prompts greedy-equal"
REAL="MAX_TOTAL_TOKENS=45000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=8192 PGM=640"
env $REAL TAG=-plD EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--layernorm-sp-lend-experts" FLAGS_MORE_B="$PL" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 16500,20000 24 > logs/plD.out 2>&1
st "4 real-like weights + lending, collectives on part streams: $(cat_diff sppair-tp4-e128-real-plD sppair-tp4-e128-real-plD) | $(facts sppair-tp4-e128-real-plD) $(tb sppair-tp4-e128-real-plD) | $(grep -c 'greedy prefix: 24/24' logs/plD.out) of 2 prompts greedy-equal; lending lines b $(grep -c 'rig: lending' logs/sppair-tp4-e128-real-plD/server-b.log)"
env $REAL TAG=-plE REUSE_A=-plD EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--layernorm-sp-lend-experts" FLAGS_MORE_B="$PL --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 16500,20000 24 > logs/plE.out 2>&1
st "5 real-like weights + lending, pull transport: $(cat_diff sppair-tp4-e128-real-plD sppair-tp4-e128-real-plE) | $(facts sppair-tp4-e128-real-plE 6) $(tb sppair-tp4-e128-real-plE) | $(grep 'greedy prefix' logs/plE.out | sed 's/.*greedy prefix: //' | cut -c1-8 | tr '\n' ' ')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl1 done"
