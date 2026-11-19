#!/usr/bin/env bash
# b119 validation ladder of the candidate "PL9q12s + lookup substitution", one step per call (report after each):
#   steps.sh L0      CPU   assemble research/b119/tree-cand + patch-cand.diff, all shape / identity / L3 checks   ~1 min
#   steps.sh L1a     GPU   record a = snap-PL9q12                                                                 ~17 min
#   steps.sh L1b     GPU   record b = candidate, SGLANG_OPT_DFLASH_LOOKUP=0                                       ~17 min
#   steps.sh L1c     GPU   record c = candidate as shipped (lookup on)                                            ~12 min
#   steps.sh L1cmp   CPU   compare: a == b on everything, c's answers == a's, per-rank proposals (L1b), steps     ~3 min
#   steps.sh L1d     GPU   ONLY if c's answers differ from a's: d = lookup off + another drafter (near-tie control) ~17 min
#                          (then run L1cmp again)
#   steps.sh L1f     GPU   candidate, lookup on, 6-layer DUMMY-weight model, short list (lookup can fire there)    ~8 min
#   steps.sh L1e     GPU   the same with lookup off (only if L1f shows substitutions)                             ~10 min
#   steps.sh L1cmpdum CPU  compare e / f (ranks with lookup on, answers, substitutions, veto, V3)                ~2 min
#   steps.sh L1s     GPU   candidate, lookup ON, SIMULATED acceptance (fixed token 100), --sim list            ~7 min
#   steps.sh L1t     GPU   the same with lookup OFF (walk-only twin)                                             ~7 min
#   steps.sh L1cmpsim CPU  per-rank proposals (lookup on), substituted rows, replies / lengths / finish / usage  ~1 min
#   steps.sh L2r     GPU   rungs 1 / 4 / 16 x 4 turns x 220, one replica row, memory at ready vs b110            ~17 min
#   steps.sh L2s     GPU   6 soak rounds                                                                          ~21 min
# GPU steps go through rig/gpu_slot.sh (one job at a time); each slot stays under 30 minutes.
# Env: CAND (container path of the candidate tree, default /work/serving/research/b119/tree-cand).
set -uo pipefail
S=/home/ubuntu/okc-work/serving; B=$S/research/b119
CAND=${CAND:-/work/serving/research/b119/tree-cand}
L=$S/rig/logs
case ${1:?step} in
  L0) bash $B/assemble.sh 2>&1 | tee $L/b119-L0.out ;;
  L1a | L1b | L1c | L1d | L1e | L1f | L1s | L1t)
    k=${1#L1}
    $S/rig/gpu_slot.sh b119-L1$k bash $B/pair_lookup.sh record $k $CAND > $L/b119-L1$k.out 2>&1
    tail -25 $L/b119-L1$k.out ;;
  L1cmp) bash $B/pair_lookup.sh compare $CAND ;;
  L1cmpdum) PAIR_DUMMY=1 bash $B/pair_lookup.sh compare $CAND ;;
  L1cmpsim) PAIR_SIM=1 bash $B/pair_lookup.sh compare $CAND ;;
  L2r) $S/rig/gpu_slot.sh b119-L2r bash $B/rung_cand.sh rungs $CAND > $L/b119-L2r.out 2>&1; grep "b119-L2" $L/chain-pl.status | tail -2 ;;
  L2s) $S/rig/gpu_slot.sh b119-L2s bash $B/rung_cand.sh soak $CAND > $L/b119-L2s.out 2>&1; grep "b119-L2" $L/chain-pl.status | tail -2 ;;
  L2x) $S/rig/gpu_slot.sh b119-L2x bash $B/rung_cand.sh x16 $CAND > $L/b119-L2x.out 2>&1; grep "b119-L2" $L/chain-pl.status | tail -3 ;;
  L2x32) $S/rig/gpu_slot.sh b119-L2x32 bash $B/rung_cand.sh x32 $CAND > $L/b119-L2x32.out 2>&1; grep "b119-L2" $L/chain-pl.status | tail -3 ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
