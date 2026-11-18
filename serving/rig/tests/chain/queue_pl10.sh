#!/usr/bin/env bash
# Pipelined SP passes, queue 10 (after pl9): the two steps queue pl7 did not reach, on tonight's tree snap-PL5.
#   1. failure injection: the second part raises in the third pipelined pass: an error, not a hang
#   2. cold cache: judge shape with the pipeline flags from an empty cache home, eager module loading: nothing compiled
#      while serving
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL5
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl9 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
TAG=-plP REUSE_A=-plM CHUNK=16384 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_BREAK=raise" FLAGS_MORE="--max-prefill-tokens 16384" \
  FLAGS_MORE_B="--layernorm-sp-pipeline-min-tokens 8192 --layernorm-sp-pipeline-pull" \
  timeout 900 tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 12345,10238,16383,2x8192,3x6000,40000 24 > logs/plP.out 2>&1
st "pl10-1 PL5 failure injection (pair script exit $?; an error, not a hang, expected): injected errors logged $(grep -c 'rig: RIG_PIPELINE_BREAK=raise$\|RuntimeError: rig: RIG_PIPELINE_BREAK=raise' logs/sppair-tp4-e128h64-plP/server-b.log), 'Scheduler hit an exception' $(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128h64-plP/server-b.log), watchdog $(grep -c 'watchdog timeout' logs/sppair-tp4-e128h64-plP/server-b.log)"
# Eager loading costs 2.2 GB per rank on the one card: 8,192-row passes (two 4,096-row halves), as the earlier eager rungs.
TAG=-plcold COLD=1 KV=95000 PGM=640 FIRST4=10000 CHUNK=8192 EXTRA_ENV="RIG_LOG_PIPELINE=1" RIG_LAZY=0 tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-min-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL5-cold.out 2>&1
st "pl10-2 PL5 cold cache, judge shape with the pipeline flags (eager loading): $(grep -c 'failed=0' logs/shape-PL5-cold.out) of 2 rungs clean; $(grep 'new cache files' logs/shape-PL5-cold.out | cut -c1-90 | tr '\n' ';') $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL5-cold.out | sed 's/.*| //'); OOM $(grep -c OutOfMemory logs/shape-snap-PL5-plcold/server.log)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl10 done"
