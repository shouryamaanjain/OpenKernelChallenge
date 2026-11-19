#!/usr/bin/env bash
# b119 chain8: after chain7 (pid 867881: L1d, L1cmp, L2r, L2s): L2x (16 conversations, substitution firing under
# load, one slot), then L2x32 (32 conversations) if it can start before 15:30 UTC.
cd /home/ubuntu/okc-work/serving
st() { echo "$1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
while kill -0 867881 2> /dev/null; do sleep 10; done
bash research/b119/steps.sh L2x > rig/logs/b119-chain-L2x.out 2>&1
if (( $(date -u +%H%M) < 1530 )); then
  X_BUDGET_S=600 bash research/b119/steps.sh L2x32 > rig/logs/b119-chain-L2x32.out 2>&1
else
  st "b119-chain8: L2x32 skipped (past 15:30 UTC)"
fi
st "b119-chain8 done"
