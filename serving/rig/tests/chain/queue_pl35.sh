#!/usr/bin/env bash
# Queue 35 (after pl34): the Nov 19 stack on the rig, as far as the card holds it.
#   1. PL9p judge shape with THREE staggered parts per pass (5,464-row parts in 16,392-row passes = layout A3 at half
#      size) + two decode replica rows + lending + pull: first turn 40,000 tokens, 6 turns, 52,000-token pool.
#   2. The same soak as pl33-1 with the pass bound at 176 KB per row instead of 224 (shim RIG_PASS_ROW_BYTES): how
#      many trims does a tighter bound cost? (224 KB: see pl33-1's trim count.) Rig timings are not valid; counts are.
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl34 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
# (Nov 17 13:05: at 16,384-row passes the card runs out with more than two parts, as in pl33-1: four ranks at
# 19.4 GiB and the 1.25 GiB taps block asked. So: 8,196-row passes as three 2,732-row parts, shim RIG_MIN_PART_TOKENS.)
TAG=-s1 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=8196 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 2 > logs/shape-PL9p-s1.out 2>&1
S=logs/shape-snap-PL9p-s1/server.log
st "pl35-1 PL9p judge shape, three staggered 2,732-row parts per 8,196-row pass + two replica rows + lending + pull (40,000-token first turn, 6 turns): $(grep -c 'failed=0' logs/shape-PL9p-s1.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep 'GPU MiB per rank at' logs/shape-PL9p-s1.out | cut -c1-120); $(grep -h 'pipelined pass' $S | tail -1 | cut -c1-140)"
PLAN="1:58000:6:753:0 4:10000:13:753:0 2:30000:13:753:0 4:9000-11000:13:753:1" KV=70000 CHUNK=16384 RUNG_S=1500 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_PASS_ROW_BYTES=180224" \
  tests/varied_mem.sh $T k7 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-PL9p-k7.out 2>&1
S=logs/varied-snap-PL9p-k7/server.log; O=logs/varied-PL9p-k7.out
st "pl35-2 PL9p soak, two 8,192-row parts, pass bound 176 KB per row: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); hung $(grep -c 'HUNG\|exit 124' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S) in $(grep -c 'pipelined pass' $S) pipelined-pass lines; $(grep '^rung' $O | sed 's/^rung //' | cut -c1-90 | tr '\n' ';' | cut -c1-400)"
# 3. Soak of three staggered parts at a size the card holds (pl33-2's 16,392-row passes do not fit): 8,196-row
#    passes as three 2,732-row parts, lending down to 1,024 rows, varied rungs.
PLAN="1:58000:6:753:0 4:10000:13:753:0 2:30000:13:753:0 4:9000-11000:13:753:1" KV=70000 CHUNK=8196 RUNG_S=1500 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_MIN_PART_TOKENS=2048" \
  tests/varied_mem.sh $T k8 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull > logs/varied-PL9p-k8.out 2>&1
S=logs/varied-snap-PL9p-k8/server.log; O=logs/varied-PL9p-k8.out
st "pl35-3 PL9p soak, three staggered 2,732-row parts per 8,196-row pass, lending + pull: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); hung $(grep -c 'HUNG\|exit 124' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep '^rung' $O | sed 's/^rung //' | cut -c1-90 | tr '\n' ';' | cut -c1-400); $(grep -h 'pipelined pass' $S | tail -1 | cut -c1-140)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl35 done"
