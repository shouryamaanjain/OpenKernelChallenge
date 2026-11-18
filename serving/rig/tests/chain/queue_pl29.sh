#!/usr/bin/env bash
# Queue 29 (after pl28): more soaks, ~35-50 min each (tests/varied_mem.sh: fresh prompts per rung, 13 turns).
#   1. snap-PL5p (tonight's alternative): lending + pipeline (pulled halves of 16,384-row passes)
#   2. snap-PL9p with THREE parts per pass (part 5,464 rows of 16,384-row passes: a multiple of the rank count), lending down to 1,024 rows
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl28 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
soak() {  # tree tag title
  local S=logs/varied-snap-$1-$2/server.log O=logs/varied-$1-$2.out
  st "$3: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); hung $(grep -c 'HUNG\|exit 124' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep '^rung' $O | sed 's/ | GPU MiB.*//' | cut -c1-90 | tr '\n' ';' | cut -c1-500)"
}
PLAN="1:74160:13:753:0 4:10000:13:753:0 1:60000:13:753:0 4:9000-11000:13:753:1" KV=95000 CHUNK=16384 RUNG_S=1500 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1" \
  tests/varied_mem.sh /work/serving/snap-PL5p k3 --layernorm-sp-lend-experts --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull > logs/varied-PL5p-k3.out 2>&1
soak PL5p k3 "pl29-1 PL5p soak, pulled halves of 16,384-row passes, lending"
PLAN="1:74160:13:753:0 4:10000:13:753:0 2:30000:13:753:0" KV=95000 CHUNK=16384 RUNG_S=1500 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" \
  tests/varied_mem.sh /work/serving/snap-PL9p k4 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 5464 --layernorm-sp-pipeline-pull > logs/varied-PL9p-k4.out 2>&1
soak PL9p k4 "pl29-2 PL9p soak, three parts per 16,384-row pass, lending + pull"
./ctl.sh stop > /dev/null 2>&1
st "queue pl29 done"
