#!/usr/bin/env bash
# Queue 39 (after pl38): where the host time of a pipelined part's layer goes (shim RIG_HOST_PROFILE: cProfile of
# the part threads from the second pass on). PL9p, 1 conversation, 40,000-token first turn, 2 turns, two 8,192-row
# parts per 16,384-row pass, lending + pull. Output: logs/hostprof/host-profile-<pid>.txt (one per rank).
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl43 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
docker exec okc-serve rm -rf /work/serving/rig/logs/hostprof
TAG=-hp KV=52000 PGM=640 FIRST1=40000 TURNS=2 RUNGS="1" EXTRA_ENV="RIG_HOST_PROFILE=/work/serving/rig/logs/hostprof" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9p-hp.out 2>&1
st "pl39 PL9p host profile of pipelined parts: $(grep -c 'failed=0' logs/shape-PL9p-hp.out) of 1 rungs clean; profiles $(ls logs/hostprof 2>/dev/null | wc -l); $(head -1 logs/hostprof/$(ls logs/hostprof 2>/dev/null | head -1) 2>/dev/null)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl39 done"
