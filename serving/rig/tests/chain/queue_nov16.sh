#!/usr/bin/env bash
# Rig queue of Nov 16 (one GPU): W4's chain first (Nov 17 check 2), then X3 = W3 + decode replicas (its own chain with
# the flag off, kernel steps included, then the replica add-on with the replicated o_proj on both sides), then V6's.
cd /home/ubuntu/okc-work/serving/rig
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
UF="$BASEF --flag mem-fraction-static=0.78 --flag layernorm-sp-lend-experts --flag layernorm-sp-replicate-o-proj"
NAME=W4 SKIP_KERNEL=1 FLAGSET="$UF" tests/chain/chain_W3.sh /work/serving/snap-W4 > logs/chain-W4.out 2>&1
echo "chain W4 exit $? $(date -u +%T)" >> logs/chain-np.status
tests/chain/chain_replicas.sh /work/serving/snap-X3 X3 "--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj" > logs/chain-X3-rep.out 2>&1
echo "replica chain X3 exit $? $(date -u +%T)" >> logs/chain-np.status
NAME=X3 FLAGSET="$UF" tests/chain/chain_W3.sh /work/serving/snap-X3 > logs/chain-X3.out 2>&1
echo "chain X3 exit $? $(date -u +%T)" >> logs/chain-np.status
NAME=V6 SKIP_KERNEL=1 FLAGSET="$BASEF --flag mem-fraction-static=0.73 --flag layernorm-sp-lend-experts" \
  tests/chain/chain_V5.sh /work/serving/snap-V6 > logs/chain-V6.out 2>&1
echo "chain V6 exit $? $(date -u +%T)" >> logs/chain-np.status
