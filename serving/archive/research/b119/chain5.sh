#!/usr/bin/env bash
# b119 chain5: after the running L1f (pid 817195): L2r FIRST (simulated fixed-token acceptance makes replies periodic,
# so substitutions fire: per-rank proposals with the lookup on, chat route + a /generate probe), then L1b, L1c,
# L1cmp, L1cmpdum, [L1d], L2s (real acceptance). L1e is skipped: L1f showed no substitution on the dummy model.
cd /home/ubuntu/okc-work/serving
st() { echo "$1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
while kill -0 817195 2> /dev/null; do sleep 10; done
st "b119-chain5: L1f finished; L2r next"
bash research/b119/steps.sh L2r > rig/logs/b119-chain-L2r.out 2>&1
bash research/b119/steps.sh L1b > rig/logs/b119-chain-L1b.out 2>&1
bash research/b119/steps.sh L1c > rig/logs/b119-chain-L1c.out 2>&1
bash research/b119/steps.sh L1cmp > rig/logs/b119-chain-L1cmp.out 2>&1
bash research/b119/steps.sh L1cmpdum > rig/logs/b119-chain-L1cmpdum.out 2>&1
st "b119-L1 compare (dummy f): $(grep -E 'RANKS|^TOTAL|EQUAL|DIFFER|failed' rig/logs/b119-pairdum/compare.out 2> /dev/null | tr '\n' ';' | cut -c1-700)"
if grep -q "LOOKUP ANSWERS a vs c: FAIL" rig/logs/b119-pair/compare.out; then
  st "b119-chain: c's answers differ from a's: running L1d (lookup off, other drafter)"
  bash research/b119/steps.sh L1d > rig/logs/b119-chain-L1d.out 2>&1
  bash research/b119/steps.sh L1cmp > rig/logs/b119-chain-L1cmp2.out 2>&1
fi
bash research/b119/steps.sh L2s > rig/logs/b119-chain-L2s.out 2>&1
st "b119-chain5 done"
