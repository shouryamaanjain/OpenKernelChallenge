#!/usr/bin/env bash
# Pipelined SP passes, queue 7 (= queues 4-6 reordered: what decides tonight's flag set first). After queue pl3.
#   A. 32,768-row passes: the pair against 16,384-row chunks, then the judge-shape rung with and without the pipeline
#   B. the pulled reduce-scatter against the sum of all-gathered addends (real-like weights)
#   C. the rest of queue 4: odd splits, odd splits with lending, failure injection, cold cache
#   1. odd splits (dummy, pull): the same tree without / with the pipeline at threshold 8,192 under 16,384-row
#      chunks: prompts 12,345 (parts 6,168 + 6,177), 10,238, 16,383, 2x8192 (cut on a boundary), 3x6000 (cut inside
#      a later sequence), 40,000. The row partition differs from the synchronous side, so sums may round differently:
#      greedy continuations and a small relative error are the criteria, not bit identity.
#   2. the same with lending (10,238 rows: one half below the lending threshold, one above)
#   3. 32,768-row passes as two 16,384-row halves against 16,384-row chunks (dummy, pull): bit-identical expected
#   4. failure injection: the second part raises in the third pipelined pass: an error, not a hang
#   5. cold cache: judge shape with the pipeline flags from an empty cache home: nothing compiled while serving
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL5; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl3 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cat_diff() { docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$1-a $D/$2-b --kinds hs 2>&1 | grep -v "bit-identical" | tr '\n' ';' | cut -c1-700; }
facts() { grep -h "rig: pipelined pass\|SP pipeline" logs/$1/server-b.log | sed 's/.*rig: //; s/.*\] SP pipeline/SP pipeline/' | sort | uniq -c | sort -rn | head -${2:-3} | tr '\n' ';' | cut -c1-400; }
greedy() { grep 'greedy prefix' logs/$1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' '; }
ODD="12345,10238,16383,2x8192,3x6000,40000"
P8="--layernorm-sp-pipeline-min-tokens 8192 --layernorm-sp-pipeline-pull"

# A0. a pass holding a sequence WITH a cached prefix and a second sequence the cut falls in ("2x20000": the second
#     16,384-row pass is the first prompt's last 3,616 rows + the second prompt's first 12,768): same row partition
#     as the synchronous 8,192-row side, so bit-identical expected
TAG=-plR CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" \
  FLAGS_MORE="--max-prefill-tokens 8192" FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 2x20000,24600 24 > logs/plR.out 2>&1
st "pl7-A0 PL5 two sequences in a pass, one with a cached prefix, cut inside the other (bit-identical expected): $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/sppair-tp4-e128h64-plR-a $D/sppair-tp4-e128h64-plR-b 2>&1 | grep -v 'bit-identical' | tr '\n' ';' | cut -c1-500) | $(facts sppair-tp4-e128h64-plR) | greedy $(greedy plR)| prefill batches b: $(grep -o '#new-token: [0-9]*' logs/sppair-tp4-e128h64-plR/server-b.log | awk '{print $2}' | tr '\n' ' ' | cut -c1-120)"
TAG=-plO CHUNK=16384 PGM=640 MAX_TOTAL_TOKENS=50000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--max-prefill-tokens 16384" \
  FLAGS_MORE_B="--chunked-prefill-size 32768 --max-prefill-tokens 32768 --layernorm-sp-pipeline-min-tokens 32768 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 33000,40000 24 > logs/plO.out 2>&1
st "pl4-3 PL5 32,768-row passes as two 16,384-row halves vs 16,384-row chunks (bit-identical expected): $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/sppair-tp4-e128h64-plO-a $D/sppair-tp4-e128h64-plO-b 2>&1 | grep -v 'bit-identical' | tr '\n' ';' | cut -c1-500) | $(facts sppair-tp4-e128h64-plO) | greedy $(greedy plO)| OOM b $(grep -c OutOfMemory logs/sppair-tp4-e128h64-plO/server-b.log)"
for v in pl32 sync32; do
  flags="--max-prefill-tokens 32768 --layernorm-sp-lend-experts"
  [[ $v == pl32 ]] && flags="$flags --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull"
  ( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > logs/shape-PL5-$v.smi 2>&1 & echo $! > logs/shape-PL5-$v.smi.pid )
  TAG=-$v RUNGS=1 FIRST1=40000 TURNS=6 KV=50000 PGM=640 CHUNK=32768 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T $flags > logs/shape-PL5-$v.out 2>&1
  kill $(cat logs/shape-PL5-$v.smi.pid) 2> /dev/null
  st "pl5 PL5 judge shape with 32,768-row passes ($v): $(grep -c 'failed=0' logs/shape-PL5-$v.out) of 1 rung clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL5-$v.out | sed 's/.*| //'); peak used $(sort -n logs/shape-PL5-$v.smi | tail -1) MiB; OOM $(grep -c OutOfMemory logs/shape-snap-PL5-$v/server.log); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL5-$v/server.log); $(grep -h 'rig: pipelined pass' logs/shape-snap-PL5-$v/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -2 | tr '\n' ';' | cut -c1-200) $(grep 'rung\|prefill batch sizes' logs/shape-PL5-$v.out | cut -c1-140 | tr '\n' ';')"
done
REAL="MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=4096 PGM=640"
PL8="--chunked-prefill-size 8192 --max-prefill-tokens 8192 --layernorm-sp-pipeline-min-tokens 8192"
env $REAL TAG=-plQ REUSE_A=-plK EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=2048" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 4096" FLAGS_MORE_B="$PL8 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,12400,16500 24 > logs/plQ.out 2>&1
L=logs/sppair-tp4-e128-real-plQ/server-b.log
st "pl6 PL5 real-like weights + lending, pulled reduce-scatter against the sum of all-gathered addends: sum-check lines $(grep -c 'rig: pipeline sum check' $L), with a difference $(grep 'rig: pipeline sum check' $L | grep -vc ': 0 of'), last: $(grep -h 'rig: pipeline sum check' $L | tail -1 | sed 's/.*rig: //' | cut -c1-170); gathers differing $(grep -c 'DIFFERS' $L); OOM $(grep -c OutOfMemory $L); exceptions $(grep -c 'Scheduler hit an exception' $L)"
TAG=-plM CHUNK=16384 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--max-prefill-tokens 16384" FLAGS_MORE_B="$P8" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T $ODD 24 > logs/plM.out 2>&1
st "pl4-1 PL5 odd splits, dummy, pull (same tree without / with the pipeline from 8,192 rows): $(cat_diff sppair-tp4-e128h64-plM sppair-tp4-e128h64-plM) | $(facts sppair-tp4-e128h64-plM) | greedy $(greedy plM)| exceptions b $(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128h64-plM/server-b.log)"
TAG=-plN CHUNK=16384 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--max-prefill-tokens 16384 --layernorm-sp-lend-experts" FLAGS_MORE_B="$P8" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T $ODD 24 > logs/plN.out 2>&1
st "pl4-2 PL5 odd splits with lending: $(cat_diff sppair-tp4-e128h64-plN sppair-tp4-e128h64-plN) | $(facts sppair-tp4-e128h64-plN) | lending b $(grep -h 'rig: expert lending' logs/sppair-tp4-e128h64-plN/server-b.log | tail -1 | sed 's/.*rig: //' | cut -c1-70) | greedy $(greedy plN)| exceptions b $(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128h64-plN/server-b.log)"
TAG=-plP REUSE_A=-plM CHUNK=16384 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_BREAK=raise" FLAGS_MORE="--max-prefill-tokens 16384" FLAGS_MORE_B="$P8" \
  timeout 600 tests/run_sp_tree_pair.sh 4 -e128h64 $T $T $ODD 24 > logs/plP.out 2>&1
st "pl4-4 PL5 failure injection (pair script exit $?; an error, not a hang, expected): injected errors logged $(grep -c 'RIG_PIPELINE_BREAK=raise' logs/sppair-tp4-e128h64-plP/server-b.log), 'Scheduler hit an exception' $(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128h64-plP/server-b.log), watchdog $(grep -c 'watchdog timeout' logs/sppair-tp4-e128h64-plP/server-b.log)"
TAG=-plcold COLD=1 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1" RIG_LAZY=0 tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-PL5-cold.out 2>&1
st "pl4-5 PL5 cold cache, judge shape with the pipeline flags (eager loading): $(grep -c 'failed=0' logs/shape-PL5-cold.out) of 2 rungs clean; $(grep 'new cache files' logs/shape-PL5-cold.out | cut -c1-90 | tr '\n' ';') $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL5-cold.out | sed 's/.*| //')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl7 done"
