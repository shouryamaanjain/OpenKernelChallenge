#!/usr/bin/env bash
# Pipelined SP passes, queue 2: the trimmed tree (snap-PL2 = wt-pl without CE5's pulled gather, the replica rows'
# Python side and the chained all-reduce timing; with the load-time exchange timing). Runs after queue pl1.
#   1. dummy, pull transport, one- and two-sequence passes                      (bit-identical expected)
#   2. real-like weights + lending, pull transport, with the check              (rounding-level differences)
#   3. real-like weights + lending, collectives on the parts' streams           (bit-identical expected)
#   4. judge shape, tonight's flag set + pipeline (pull): rungs of 1 and 4 users, peak memory sampled
#   5. 16 users, 8,192-row passes of several prompts split by the pipeline (threshold 8,192)
#   6. judge twin: a 40,000-token prompt synchronous, pipelined in 16,384-row passes, pipelined in 32,768-row passes
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL3; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl1 done\|pl3 go" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
PL="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-min-tokens 16384"
cat_diff() { docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$1-a $D/$2-b 2>&1 | grep -v "bit-identical" | tr '\n' ';' | cut -c1-460; }
facts() { grep -h "rig: pipelined pass\|rig: pipeline check\|SP pipeline exchange" logs/$1/server-b.log | sed 's/.*rig: //; s/.*\] SP pipeline/SP pipeline/' | sort | uniq -c | sort -rn | head -${2:-3} | tr '\n' ';' | cut -c1-520; }
tb() { echo "tracebacks b $(grep -c Traceback logs/$1/server-b.log)"; }

TAG=-plF CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" \
  FLAGS_MORE="--max-prefill-tokens 8192" FLAGS_MORE_B="$PL --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x9000,33000 24 > logs/plF.out 2>&1
st "pl2-1 dummy, pull transport, one- and two-sequence passes: $(cat_diff sppair-tp4-e128h64-plF sppair-tp4-e128h64-plF) | $(facts sppair-tp4-e128h64-plF 5) $(tb sppair-tp4-e128h64-plF) | greedy-equal prompts $(grep -c 'greedy prefix: 24/24' logs/plF.out)"
for kind in shift nofence; do
  TAG=-plF$kind REUSE_A=-plF CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_BREAK=$kind" \
    FLAGS_MORE="--max-prefill-tokens 8192" FLAGS_MORE_B="$PL --layernorm-sp-pipeline-pull" \
    tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x9000,33000 24 > logs/plF$kind.out 2>&1
  st "pl2-1c NEGATIVE CONTROL $kind (must differ): $(cat_diff sppair-tp4-e128h64-plF sppair-tp4-e128h64-plF$kind) | $(tb sppair-tp4-e128h64-plF$kind) | greedy-equal prompts $(grep -c 'greedy prefix: 24/24' logs/plF$kind.out)"
done
REAL="MAX_TOTAL_TOKENS=45000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=8192 PGM=640"
env $REAL TAG=-plG EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--layernorm-sp-lend-experts" FLAGS_MORE_B="$PL --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 16500,20000 24 > logs/plG.out 2>&1
st "pl2-2 real-like weights + lending, pull transport: $(cat_diff sppair-tp4-e128-real-plG sppair-tp4-e128-real-plG) | $(facts sppair-tp4-e128-real-plG 6) $(tb sppair-tp4-e128-real-plG) | $(grep 'greedy prefix' logs/plG.out | sed 's/.*greedy prefix: //' | cut -c1-8 | tr '\n' ' ')"
env $REAL TAG=-plH REUSE_A=-plG EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--layernorm-sp-lend-experts" FLAGS_MORE_B="$PL" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 16500,20000 24 > logs/plH.out 2>&1
st "pl2-3 real-like weights + lending, collectives on part streams: $(cat_diff sppair-tp4-e128-real-plG sppair-tp4-e128-real-plH) | $(facts sppair-tp4-e128-real-plH) $(tb sppair-tp4-e128-real-plH) | $(grep 'greedy prefix' logs/plH.out | sed 's/.*greedy prefix: //' | cut -c1-8 | tr '\n' ' ')"

( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > logs/shape-PL2.smi 2>&1 & echo $! > logs/shape-PL2.smi.pid )
TAG=-pl KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-PL2.out 2>&1
kill $(cat logs/shape-PL2.smi.pid) 2> /dev/null
st "pl2-4 judge shape (lending + pipeline pull): $(grep -c 'failed=0' logs/shape-PL2.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL2.out | sed 's/.*| //'); peak used $(sort -n logs/shape-PL2.smi | tail -1) MiB; $(grep -h 'rig: pipelined pass' logs/shape-snap-PL3-pl/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -3 | tr '\n' ';' | cut -c1-260) tracebacks $(grep -c Traceback logs/shape-snap-PL3-pl/server.log); $(grep 'rung' logs/shape-PL2.out | cut -c1-90 | tr '\n' ';')"
TAG=-c16pl RUNGS=16 FIRST4=4000 TURNS=6 KV=80000 PGM=640 CHUNK=8192 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-min-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape16-PL2.out 2>&1
st "pl2-5 16 users, 8,192-row passes split by the pipeline: $(grep 'rung 16' logs/shape16-PL2.out | cut -c1-110); $(grep -h 'rig: pipelined pass' logs/shape-snap-PL3-c16pl/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -3 | tr '\n' ';' | cut -c1-260) tracebacks $(grep -c Traceback logs/shape-snap-PL3-c16pl/server.log)"

PROMPTS="40000" KV=70000 tests/twin_run.sh $T pl2-sync --enable-layernorm-sp > logs/twin-pl2-sync.out 2>&1
PROMPTS="40000" KV=70000 tests/twin_run.sh $T pl2-p16 --enable-layernorm-sp --layernorm-sp-pipeline-min-tokens 16384 > logs/twin-pl2-p16.out 2>&1
PROMPTS="40000" KV=70000 CHUNK=32768 tests/twin_run.sh $T pl2-p32 --enable-layernorm-sp --max-prefill-tokens 32768 --layernorm-sp-pipeline-min-tokens 32768 > logs/twin-pl2-p32.out 2>&1
st "pl2-6 twins done: sync $(ls logs/twin-pl2-sync/rank*.jsonl 2>/dev/null | wc -l) ranks, p16 $(ls logs/twin-pl2-p16/rank*.jsonl 2>/dev/null | wc -l), p32 $(ls logs/twin-pl2-p32/rank*.jsonl 2>/dev/null | wc -l)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl2 done"
