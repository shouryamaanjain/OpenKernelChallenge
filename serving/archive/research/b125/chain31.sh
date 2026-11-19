#!/usr/bin/env bash
# b125 ladder for the consensus candidate (main thread, Nov 19): every GPU step on ONE tree, each through
# rig/gpu_slot.sh (the steps call it themselves), ordered by how much each can kill.
#   bash research/b125/chain27.sh [HOST_TREE]     default research/b125/q31/tree-cand31
# Status lines "b125-chain31 ..." in rig/logs/chain-pl.status; outputs rig/logs/b125-31-*.out.
# The chain writes a line after every step whatever its result: READ EACH RESULT ITSELF.
set -uo pipefail
S=/home/ubuntu/okc-work/serving; cd $S
HOST=${1:-$S/research/b125/q31/tree-cand31}
export CAND=${HOST/#\/home\/ubuntu\/okc-work/\/work}
TAG=cand31
st() { echo "b125-chain31: $1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
[[ -d $HOST/python/sglang ]] || { st "RED no tree $HOST"; exit 1; }
K=$HOST/python/sglang/kernels/ops/speculative/dflash.py
st "start tree $HOST (constants: $(grep -E '^(W|N_MIN|CONF_MAX|CONF_SLOTS|FORK_MIN|FORK_MAX|FORK_AGREE|FORK_SPLIT) = ' $K | tr '\n' ' '))"
# 0. latency of two searches + apply inside a CUDA graph (unit test print), alone on the GPU
rig/gpu_slot.sh b125-lat31 docker exec -e PYTHONDONTWRITEBYTECODE=1 okc-serve bash -c "cd /work/serving/wt-astra-dp && PYTHONPATH=$CAND/python python3 -m pytest -q -s -p no:cacheprovider ASTRA_NOTES/test_lookup.py -k 'latency'" > rig/logs/b125-31-lat.out 2>&1
st "latency rc $?: $(grep -iE 'us|latency' rig/logs/b125-31-lat.out | grep -v Warning | head -6 | tr '\n' ' ' | cut -c1-500)"
# 1. live replay on real lattices: outputs exact; kernel proposals == the offline consensus rule, step by step
rig/gpu_slot.sh b125-live31 bash research/b127/consensus-ref/live_ab3.sh $HOST $TAG > rig/logs/b125-31-live.out 2>&1
st "live replay rc $?: $(head -4 research/b127/consensus-ref/live-$TAG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-600)"
# 2. 4 ranks, simulated acceptance: lookup on (s) and off (t), then the compare
bash research/b119/steps.sh L1s > rig/logs/b125-31-L1s.out 2>&1; st "L1s rc $?"
# L1t (lookup off) is not rerun: with SGLANG_OPT_DFLASH_LOOKUP=0 neither the ring nor any lookup kernel exists, so the off run
# of chain30 (same worker off-path, recorded minutes before in the same directory) is the twin the compare reads.
st "L1t skipped: the compare uses chain30's lookup-off record (identical off-path)"
bash research/b119/steps.sh L1cmpsim > rig/logs/b125-31-L1cmpsim.out 2>&1; st "L1cmpsim rc $?: $(grep -E 'RANKS|SIM ON vs OFF|ON  TOTAL' rig/logs/b125-31-L1cmpsim.out | tr '\n' ' ' | cut -c1-500)"
# 3. rungs 1 / 4 / 16
bash research/b119/steps.sh L2r > rig/logs/b125-31-L2r.out 2>&1; st "L2r rc $?"
# 4. real weights, one turn (the one with the largest gain under the union), W / A / B on a fresh server
TREE_C=$CAND/python BUDGET=1560 rig/gpu_slot.sh b125-aab31 bash research/b118/aab.sh t00222/009 W,A,B aab31-$TAG > rig/logs/b125-31-aab.out 2>&1
st "aab rc $?: runs $(wc -l < research/b118/aab31-$TAG/runs.jsonl 2>/dev/null) | $(python3 -I research/b125/aab_steps.py research/b118/aab31-$TAG 2>&1 | grep -E 'A1 v B2|POOLED A v B' | tr '\n' ' ' | cut -c1-400)"
# 5. soak, 32 conversations, substitution firing
X_BUDGET_S=600 bash research/b119/steps.sh L2x32 > rig/logs/b125-31-L2x32.out 2>&1; st "L2x32 rc $?"
st "done"
