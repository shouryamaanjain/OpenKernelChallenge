#!/usr/bin/env bash
# Rig queue of Nov 16 after the scored-run hang (one GPU): the no-pipelining candidates first, each with the judge's
# 1- and 4-user rung shapes (tests/judge_shape_repro.sh) and its chain; then the replica tree.
cd /home/ubuntu/okc-work/serving/rig
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
UF="$BASEF --flag mem-fraction-static=0.78 --flag layernorm-sp-lend-experts --flag layernorm-sp-replicate-o-proj"
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
# Judge-shaped rungs first (the layout trees hold 0.63 GB more per rank: smaller pools than snap-U1's 150K).
KV=130000 FIRST4=24000 tests/judge_shape_repro.sh /work/serving/snap-V6 --layernorm-sp-lend-experts > logs/shape-V6.out 2>&1; st "shape V6 done: $(grep -c 'failed=0' logs/shape-V6.out) of 2 rungs clean"
KV=110000 FIRST4=20000 tests/judge_shape_repro.sh /work/serving/snap-W4 --layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj > logs/shape-W4.out 2>&1; st "shape W4 done: $(grep -c 'failed=0' logs/shape-W4.out) of 2 rungs clean"
NAME=V6 SKIP_KERNEL=1 FLAGSET="$BASEF --flag mem-fraction-static=0.73 --flag layernorm-sp-lend-experts" \
  tests/chain/chain_V5.sh /work/serving/snap-V6 > logs/chain-V6.out 2>&1; st "chain V6 exit $?"
NAME=W4 SKIP_KERNEL=1 FLAGSET="$UF" tests/chain/chain_W3.sh /work/serving/snap-W4 > logs/chain-W4.out 2>&1; st "chain W4 exit $?"
tests/chain/chain_replicas.sh /work/serving/snap-X3 X3 "--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj" > logs/chain-X3-rep.out 2>&1; st "replica chain X3 exit $?"
NAME=X3 FLAGSET="$UF" tests/chain/chain_W3.sh /work/serving/snap-X3 > logs/chain-X3.out 2>&1; st "chain X3 exit $?"
