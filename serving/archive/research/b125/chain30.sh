#!/usr/bin/env bash
# b125 short ladder for PL9q30 (= PL9q26 + one barrier in the apply kernel; outputs proven equal on the GPU by
# research/b125/q30/equiv.py). Status lines "b125-chain30 ..."; outputs rig/logs/b125-30-*.out. READ EACH RESULT ITSELF.
set -uo pipefail
S=/home/ubuntu/okc-work/serving; cd $S
HOST=$S/research/b125/q30/tree-cand30
export CAND=${HOST/#\/home\/ubuntu\/okc-work/\/work}
TAG=cand30
st() { echo "b125-chain30: $1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
[[ -d $HOST/python/sglang ]] || { st "RED no tree $HOST"; exit 1; }
st "start tree $HOST"
rig/gpu_slot.sh b125-live30 bash research/b118/live_ab2.sh $HOST $TAG > rig/logs/b125-30-live.out 2>&1
st "live replay rc $?: $(head -1 research/b115/live-$TAG.txt 2>/dev/null | cut -c1-200) | $(grep 'step by step' research/b115/live-$TAG.txt 2>/dev/null | cut -c1-260)"
bash research/b119/steps.sh L1s > rig/logs/b125-30-L1s.out 2>&1; st "L1s rc $?"
bash research/b119/steps.sh L1t > rig/logs/b125-30-L1t.out 2>&1; st "L1t rc $?"
bash research/b119/steps.sh L1cmpsim > rig/logs/b125-30-L1cmpsim.out 2>&1; st "L1cmpsim rc $?: $(grep -E 'RANKS|SIM ON vs OFF|ON  TOTAL' rig/logs/b125-30-L1cmpsim.out | tr '\n' ' ' | cut -c1-500)"
bash research/b119/steps.sh L2r > rig/logs/b125-30-L2r.out 2>&1; st "L2r rc $?"
st "done"
