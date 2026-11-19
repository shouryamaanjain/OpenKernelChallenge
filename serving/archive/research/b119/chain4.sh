#!/usr/bin/env bash
# b119 chain4 after L1a: L1f FIRST (dummy model, lookup on: does substitution fire at all?), L1e only if L1f substituted,
# then L1b, L1c (real-like model),
# compares, L1d only if c's answers differ from a's, then L2r, L2s.
cd /home/ubuntu/okc-work/serving
st() { echo "$1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
while kill -0 792016 2> /dev/null; do sleep 10; done
bash research/b119/steps.sh L1f > rig/logs/b119-chain-L1f.out 2>&1
tot=$(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/research/b119/lookup_steps.py steps \
  /work/serving/rig/logs/b119-pairdum/rec-f.json /work/serving/rig/kv/b119-pairdum-f-drafts 2> /dev/null | grep '^TOTAL')
nsub=$(grep -oP 'proposals == reference chain \K[0-9]+' <<< "$tot")
st "b119-chain: L1f (dummy model, lookup on): ${tot:-no TOTAL line}"
if [[ -n $nsub && $nsub -gt 0 ]]; then
  bash research/b119/steps.sh L1e > rig/logs/b119-chain-L1e.out 2>&1
else
  st "b119-chain: *** L1f shows NO substitution on the dummy model (see rig/logs/b119-pairdum/compare.out after L1cmpdum) ***"
fi
bash research/b119/steps.sh L1cmpdum > rig/logs/b119-chain-L1cmpdum0.out 2>&1
st "b119-L1 compare (dummy, after L1f[/L1e]): $(grep -E 'RANKS|^TOTAL|KV CONTENT|LOOKUP ANSWERS|^SUBST TOTAL|V3 ==' rig/logs/b119-pairdum/compare.out 2> /dev/null | tr '\n' ';' | cut -c1-900)"
bash research/b119/steps.sh L1b > rig/logs/b119-chain-L1b.out 2>&1
bash research/b119/steps.sh L1c > rig/logs/b119-chain-L1c.out 2>&1
bash research/b119/steps.sh L1cmp > rig/logs/b119-chain-L1cmp.out 2>&1
bash research/b119/steps.sh L1cmpdum > rig/logs/b119-chain-L1cmpdum.out 2>&1
st "b119-L1 compare (dummy): $(grep -E 'RANKS|^TOTAL|KV CONTENT|LOOKUP ANSWERS|^SUBST TOTAL|V3 ==' rig/logs/b119-pairdum/compare.out 2> /dev/null | tr '\n' ';' | cut -c1-900)"
if grep -q "LOOKUP ANSWERS a vs c: FAIL" rig/logs/b119-pair/compare.out; then
  st "b119-chain: c's answers differ from a's: running L1d (lookup off, other drafter)"
  bash research/b119/steps.sh L1d > rig/logs/b119-chain-L1d.out 2>&1
  bash research/b119/steps.sh L1cmp > rig/logs/b119-chain-L1cmp2.out 2>&1
fi
bash research/b119/steps.sh L2r > rig/logs/b119-chain-L2r.out 2>&1
bash research/b119/steps.sh L2s > rig/logs/b119-chain-L2s.out 2>&1
st "b119-chain4 done"
