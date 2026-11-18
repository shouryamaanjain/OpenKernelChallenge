#!/usr/bin/env bash
# Pipelined SP passes, queue 17 (after pl16): snap-PL10a WITHOUT the host KV tier (the judge flag
# `no enable-hierarchical-cache`; launch.sh NO_HICACHE=1), the form of the Nov 18 research check on the rig:
#   1. judge shape: lending + pull, 16,384-row passes in two parts, other SP passes pulled whole, no host tier
#   2. judge shape, no lending: whole first turns as one pass of staggered parts, no host tier
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL10a
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl16 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1 NO_HICACHE=1
TAG=-r1 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL10a-r1.out 2>&1
st "pl17-1 PL10a judge shape WITHOUT the host tier (lending + pull, two parts): $(grep -c 'failed=0' logs/shape-PL10a-r1.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL10a-r1.out | sed 's/.*| //'); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL10a-r1/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL10a-r1/server.log); tier lines $(grep -c 'hierarchical KV host pool' logs/shape-snap-PL10a-r1/server.log); $(grep 'rung' logs/shape-PL10a-r1.out | cut -c1-100 | tr '\n' ';')"
TAG=-r2 RUNGS="1 4" FIRST1=30000 FIRST4=6000 TURNS=6 KV=50000 PGM=640 CHUNK=65536 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T \
  --max-prefill-tokens 65536 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL10a-r2.out 2>&1
st "pl17-2 PL10a judge shape WITHOUT the host tier, whole first turns as one pass: $(grep -c 'failed=0' logs/shape-PL10a-r2.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL10a-r2/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL10a-r2/server.log); tier lines $(grep -c 'hierarchical KV host pool' logs/shape-snap-PL10a-r2/server.log); $(grep 'rung' logs/shape-PL10a-r2.out | cut -c1-100 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl17 done"
