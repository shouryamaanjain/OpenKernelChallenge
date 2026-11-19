#!/usr/bin/env bash
# b119 chain (Nov 19, after "tree final"): L1b, L1c, L1a again (its first recording stopped at the abort call:
# client bug, fixed), compare, then L2 rungs and soak. Each GPU step is its own rig/gpu_slot.sh slot.
cd /home/ubuntu/okc-work/serving
st() { echo "$1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
for k in L1b L1c L1a; do
  bash research/b119/steps.sh $k > rig/logs/b119-chain-$k.out 2>&1
done
bash research/b119/steps.sh L1cmp > rig/logs/b119-chain-L1cmp.out 2>&1
bash research/b119/steps.sh L2r > rig/logs/b119-chain-L2r.out 2>&1
bash research/b119/steps.sh L2s > rig/logs/b119-chain-L2s.out 2>&1
st "b119-chain done"
