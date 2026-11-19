#!/usr/bin/env bash
# b118 chain for the fork-rule candidate (main thread, Nov 19): every GPU step of the ladder on ONE tree, in order of
# how much each can kill, each through rig/gpu_slot.sh (the steps call it themselves).
#   bash research/b118/chain25.sh TREE_NAME        e.g. tree-cand25 (under research/b119/)
# Status lines go to rig/logs/chain-pl.status ("b118-chain25 ..."); outputs rig/logs/b118-25-*.out.
set -uo pipefail
S=/home/ubuntu/okc-work/serving; cd $S
T=${1:?tree name under research/b119}
HOST=$S/research/b119/$T; export CAND=/work/serving/research/b119/$T
st() { echo "b118-chain25 $T: $1 $(date -u +%T)" >> rig/logs/chain-pl.status; }
[[ -d $HOST/python/sglang ]] || { st "RED no tree $HOST"; exit 1; }
st "start (constants: $(grep -E '^(W|N_MIN|CONF_MAX|CONF_SLOTS|FORK_MIN|FORK_MAX) = ' $HOST/python/sglang/kernels/ops/speculative/dflash.py | tr '\n' ' '))"
# 1. live replay: the kernel's proposals == the offline union rule, step by step (8-10 min)
rig/gpu_slot.sh b118-live25 bash research/b118/live_ab2.sh $HOST ${T#tree-} > rig/logs/b118-25-live.out 2>&1
st "live replay rc $?: $(head -1 research/b115/live-${T#tree-}.txt 2>/dev/null | cut -c1-200) | $(grep 'step by step' research/b115/live-${T#tree-}.txt 2>/dev/null | cut -c1-260)"
# 2. 4 ranks, simulated acceptance: lookup on (s) and walk-only twin (t), then the compare
bash research/b119/steps.sh L1s > rig/logs/b118-25-L1s.out 2>&1; st "L1s rc $?"
bash research/b119/steps.sh L1t > rig/logs/b118-25-L1t.out 2>&1; st "L1t rc $?"
bash research/b119/steps.sh L1cmpsim > rig/logs/b118-25-L1cmpsim.out 2>&1; st "L1cmpsim rc $?: $(tail -3 rig/logs/b118-25-L1cmpsim.out | tr '\n' ' ' | cut -c1-600)"
# 3. rungs 1 / 4 / 16 (simulated acceptance, chat route)
bash research/b119/steps.sh L2r > rig/logs/b118-25-L2r.out 2>&1; st "L2r rc $?"
# 4. real weights, shared-cache A/B on four turns (W, A, B)
TREE_C=$CAND/python BUDGET=4500 rig/gpu_slot.sh b118-aab3 bash research/b118/aab.sh t00204/004,t00222/009,t00239/010,t00209/013 W,A,B aab3-${T#tree-} > rig/logs/b118-25-aab3.out 2>&1; st "aab3 rc $?"
# 5. soaks with substitution firing
bash research/b119/steps.sh L2x > rig/logs/b118-25-L2x.out 2>&1; st "L2x rc $?"
X_BUDGET_S=600 bash research/b119/steps.sh L2x32 > rig/logs/b118-25-L2x32.out 2>&1; st "L2x32 rc $?"
st "done"
