#!/usr/bin/env bash
# Rig queue of Nov 16, third version: after queue_nov16b.sh's two judge-shaped loads (V6, W4), the candidates without
# patch-R's leftovers: V7 = V6 - JIT RMSNorm - /generate rider (Nov 17's candidate), W5 = W4 - the same. Kernel steps
# skipped (kernel files identical to snap-V5 / snap-W3). Then the replica tree.
cd /home/ubuntu/okc-work/serving/rig
until grep -q "^shape W4 done" logs/chain-np.status; do sleep 30; done
pkill -f "[q]ueue_nov16b.sh"; sleep 1; pkill -f "chain/[c]hain_V5.sh"; pkill -f "[r]un_sp_tree_pair"; pkill -f "[l]ending_chain"; sleep 1
./ctl.sh stop > /dev/null 2>&1
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
UF="$BASEF --flag mem-fraction-static=0.78 --flag layernorm-sp-lend-experts --flag layernorm-sp-replicate-o-proj"
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
KV=130000 FIRST4=24000 tests/judge_shape_repro.sh /work/serving/snap-V7 --layernorm-sp-lend-experts > logs/shape-V7.out 2>&1; st "shape V7 done: $(grep -c 'failed=0' logs/shape-V7.out) of 2 rungs clean"
NAME=V7 SKIP_KERNEL=1 FLAGSET="$BASEF --flag mem-fraction-static=0.73 --flag layernorm-sp-lend-experts" \
  tests/chain/chain_V5.sh /work/serving/snap-V7 > logs/chain-V7.out 2>&1; st "chain V7 exit $?"
KV=110000 FIRST4=20000 tests/judge_shape_repro.sh /work/serving/snap-W5 --layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj > logs/shape-W5.out 2>&1; st "shape W5 done: $(grep -c 'failed=0' logs/shape-W5.out) of 2 rungs clean"
NAME=W5 SKIP_KERNEL=1 FLAGSET="$UF" tests/chain/chain_W3.sh /work/serving/snap-W5 > logs/chain-W5.out 2>&1; st "chain W5 exit $?"
tests/chain/chain_replicas.sh /work/serving/snap-X3 X3 "--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj" > logs/chain-X3-rep.out 2>&1; st "replica chain X3 exit $?"
