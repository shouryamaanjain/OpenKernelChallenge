#!/usr/bin/env bash
# Queue 26 (after pl24): what a pipelined part costs the HOST (shim RIG_HOST_TIME=1) on snap-PL9n: four parts double
# the launches and exchanges per layer of a pass, and the judge's gain depends on the host keeping ahead of the GPUs.
# One conversation each, 5 layers, 4 ranks (3 peers per pulled exchange; the judge has 7).
#   1. 30,000 rows as four parts (8,192 x 3 + 5,424), no lending
#   2. 16,384-row passes as two 8,192-row parts, lending on
#   3. 32,768-row passes as two 16,384-row parts, no lending (tonight's shape)
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9n
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl24 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
host() {  # tag title
  local S=logs/shape-snap-PL9n-$1/server.log
  st "$2: $(grep -c 'failed=0' logs/shape-PL9n-$1.out) of 1 rungs clean; OOM $(grep -c OutOfMemory $S); passes logged $(( $(grep -c 'rig: host time' $S) / 4 )); rank 0: $(grep -h 'rig: host time' $S | awk 'NR%4==1' | sed -n '2p;$p' | sed 's/.*rig: host time: //' | cut -c1-430 | tr '\n' '|')"
}
TAG=-h1 RUNGS="1" FIRST1=30000 TURNS=2 KV=50000 PGM=640 CHUNK=65536 EXTRA_ENV="RIG_HOST_TIME=1" tests/judge_shape_repro.sh $T \
  --max-prefill-tokens 65536 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9n-h1.out 2>&1
host h1 "pl26-1 host time, four parts of 8,192 rows, no lending"
TAG=-h2 RUNGS="1" FIRST1=40000 TURNS=2 KV=60000 PGM=640 EXTRA_ENV="RIG_HOST_TIME=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9n-h2.out 2>&1
host h2 "pl26-2 host time, two parts of 8,192 rows, lending"
TAG=-h3 RUNGS="1" FIRST1=40000 TURNS=2 KV=50000 PGM=640 CHUNK=32768 EXTRA_ENV="RIG_HOST_TIME=1" tests/judge_shape_repro.sh $T \
  --max-prefill-tokens 32768 --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-PL9n-h3.out 2>&1
host h3 "pl26-3 host time, two parts of 16,384 rows, no lending"
./ctl.sh stop > /dev/null 2>&1
st "queue pl26 done"
