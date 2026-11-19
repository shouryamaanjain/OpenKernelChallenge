#!/usr/bin/env bash
# b119 chain after L1a (pid 792016): L1b, L1c, L1cmp, L1d + L1cmp only if c's answers differ from a's, L2r, L2s.
cd /home/ubuntu/okc-work/serving
st() { echo "$1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
while kill -0 792016 2> /dev/null; do sleep 10; done
bash research/b119/steps.sh L1b > rig/logs/b119-chain-L1b.out 2>&1
bash research/b119/steps.sh L1c > rig/logs/b119-chain-L1c.out 2>&1
bash research/b119/steps.sh L1cmp > rig/logs/b119-chain-L1cmp.out 2>&1
if grep -q "LOOKUP ANSWERS a vs c: FAIL" rig/logs/b119-pair/compare.out; then
  st "b119-chain: c's answers differ from a's: running L1d (lookup off, other drafter)"
  bash research/b119/steps.sh L1d > rig/logs/b119-chain-L1d.out 2>&1
  bash research/b119/steps.sh L1cmp > rig/logs/b119-chain-L1cmp2.out 2>&1
fi
bash research/b119/steps.sh L2r > rig/logs/b119-chain-L2r.out 2>&1
bash research/b119/steps.sh L2s > rig/logs/b119-chain-L2s.out 2>&1
st "b119-chain2 done"
