#!/usr/bin/env bash
# Rig queue of Nov 16, seventh version: validation of V9 (V8 + load-time warm-ups), tonight's candidate if it passes.
# Starts when V9's cold-cache ladder (logs/shape-V9-cold.out) is done. RIG_LAZY=1 keeps lazy kernel loading in the
# memory-tight steps (four eager-loading ranks do not fit beside 16,384-row passes on one card); the eager mode
# itself gets its own run with 8,192-row chunks.
cd /home/ubuntu/okc-work/serving/rig
until grep -q "SHAPE REPRO" logs/shape-V9-cold.out; do sleep 30; done
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
: > logs/chain-np.status
TAG=-eager CHUNK=8192 KV=70000 PGM=640 FIRST1=40000 FIRST4=10000 tests/judge_shape_repro.sh /work/serving/snap-V9 --layernorm-sp-lend-experts > logs/shape-V9.out 2>&1
st "shape V9 (eager loading, 8,192-row chunks) done: $(grep -c 'failed=0' logs/shape-V9.out) of 2 rungs clean"
export RIG_LAZY=1
NAME=V9 SKIP_KERNEL=1 FLAGSET="$BASEF --flag mem-fraction-static=0.73 --flag layernorm-sp-lend-experts" \
  tests/chain/chain_V5.sh /work/serving/snap-V9 > logs/chain-V9.out 2>&1
st "chain V9 exit $?: $(grep '^OVERALL' logs/chain-V9.out | cut -c1-80)"
TAG=-c16 RUNGS=16 FIRST4=4000 TURNS=6 KV=100000 PGM=640 tests/judge_shape_repro.sh /work/serving/snap-V9 --layernorm-sp-lend-experts > logs/shape16-V9.out 2>&1
st "shape16 V9 done: $(grep 'rung 16' logs/shape16-V9.out | cut -c1-110)"
# the chain's dumps are not reused: free the disk (the reference dumps stay)
docker exec okc-serve bash -c 'cd /work/serving/rig/hid && rm -rf *V9* *v916*'
st "queue g done; disk: $(df -h / | tail -1 | awk '{print $4}') free"
