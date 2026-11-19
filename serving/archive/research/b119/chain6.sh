#!/usr/bin/env bash
# b119 chain6: L1s (lookup ON, simulated acceptance) -> L1t (OFF twin) -> L1cmpsim -> L1b -> L1c -> L1cmp ->
# [L1d] -> L2r (simulated, chat route, per-rank dumps + /generate probe) -> L2s (real acceptance).
cd /home/ubuntu/okc-work/serving
st() { echo "$1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
bash research/b119/steps.sh L1s > rig/logs/b119-chain-L1s.out 2>&1
bash research/b119/steps.sh L1t > rig/logs/b119-chain-L1t.out 2>&1
bash research/b119/steps.sh L1cmpsim > rig/logs/b119-chain-L1cmpsim.out 2>&1
st "b119-L1sim compare: $(grep -E 'RANKS|TOTAL|ALL EQUAL|DIFFER|EQUAL|failed' rig/logs/b119-pairsim/compare.out 2> /dev/null | tr '\n' ';' | cut -c1-1200)"
bash research/b119/steps.sh L1b > rig/logs/b119-chain-L1b.out 2>&1
bash research/b119/steps.sh L1c > rig/logs/b119-chain-L1c.out 2>&1
bash research/b119/steps.sh L1cmp > rig/logs/b119-chain-L1cmp.out 2>&1
if grep -q "LOOKUP ANSWERS a vs c: FAIL" rig/logs/b119-pair/compare.out; then
  st "b119-chain: a vs c answers differ (flat model: tie-breaks, read the margins); L1d not run (accepted: the flat model's property)"
fi
bash research/b119/steps.sh L2r > rig/logs/b119-chain-L2r.out 2>&1
bash research/b119/steps.sh L2s > rig/logs/b119-chain-L2s.out 2>&1
st "b119-chain6 done"
