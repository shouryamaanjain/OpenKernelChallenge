#!/usr/bin/env bash
# b119 chain7: after the pending L1c (pid 851540): L1d (candidate, lookup OFF, a DIFFERENT drafter: other rows 1-7 in
# every verify block, same anchors under real acceptance ~0, so answers equal a's / b's only if row 0 is computed
# independently of rows 1-7, bit for bit, on our kernels) -> L1cmp -> L2r -> L2s.
cd /home/ubuntu/okc-work/serving
st() { echo "$1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
while kill -0 851540 2> /dev/null; do sleep 10; done
bash research/b119/steps.sh L1d > rig/logs/b119-chain-L1d.out 2>&1
bash research/b119/steps.sh L1cmp > rig/logs/b119-chain-L1cmp.out 2>&1
bash research/b119/steps.sh L2r > rig/logs/b119-chain-L2r.out 2>&1
bash research/b119/steps.sh L2s > rig/logs/b119-chain-L2s.out 2>&1
st "b119-chain7 done"
