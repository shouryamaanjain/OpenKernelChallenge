#!/usr/bin/env bash
# After the replica pair test: validation chains of the no-pipelining variants (kernel steps skipped: their kernel
# files are byte-identical to snap-V5 / snap-W3, whose kernel steps passed).
cd /home/ubuntu/okc-work/serving/rig
until grep -q "REPLICA REAL PAIR" logs/replica-real-pair-b.out; do sleep 30; done
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
NAME=V6 SKIP_KERNEL=1 FLAGSET="$BASEF --flag mem-fraction-static=0.73 --flag layernorm-sp-lend-experts" \
  tests/chain/chain_V5.sh /work/serving/snap-V6 > logs/chain-V6.out 2>&1
echo "chain V6 exit $? $(date -u +%T)" >> logs/chain-np.status
NAME=W4 SKIP_KERNEL=1 FLAGSET="$BASEF --flag mem-fraction-static=0.78 --flag layernorm-sp-lend-experts --flag layernorm-sp-replicate-o-proj" \
  tests/chain/chain_W3.sh /work/serving/snap-W4 > logs/chain-W4.out 2>&1
echo "chain W4 exit $? $(date -u +%T)" >> logs/chain-np.status
