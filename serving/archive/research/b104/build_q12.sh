#!/usr/bin/env bash
# Build PL9q12a (wt-pl9xa -> patch-PL9q12a.diff) and/or PL9q12 (wt-pl9x -> patch-PL9q12.diff) from scratch on a PL9q11
# patch: one run re-bases both on a new PL9q11. Each tree: reset to 297e54fd, PL9q11, the code pieces, the prose trims,
# rig/build_patch.sh, then identity_check_q12.py against base + PL9q11.
#   build_q12.sh [a|full|both] [PL9Q11_PATCH]       (defaults: both, /home/ubuntu/okc-work/serving/patch-PL9q11.diff)
# Pieces: pieceB.diff (API rider), pieceC1.diff (SGLANG_SPEC_TP_SYNC default "rng"), pieceA.diff (F1 + warm-up + row
# gate; regenerated here from the PL9q11 tree by make_pieceA.py). Trims: PL9q12a = trim_docs_C1 + trim_cuh_A1 (first,
# fact-preserving pass); PL9q12 = trim_f1 + trim_cuh_A + trim_cuh_B + trim_docs_C (second, harder pass) + trim_extra.
set -euo pipefail
S=/home/ubuntu/okc-work/serving; B=$S/research/b104
WHICH=${1:-both}; Q11=${2:-$S/patch-PL9q11.diff}
cp $Q11 $B/patch-PL9q11.used.diff
echo "PL9q11 used: $(stat -c %s $B/patch-PL9q11.used.diff) B sha256 $(sha256sum $B/patch-PL9q11.used.diff | cut -c1-16)"
REF=/tmp/b104-q11ref; git -C $S/sglang worktree remove --force $REF > /dev/null 2>&1 || true; rm -rf $REF
git -C $S/sglang worktree prune; git -C $S/sglang worktree add --detach $REF 297e54fd > /dev/null 2>&1
(cd $REF && git apply $B/patch-PL9q11.used.diff)
python3 $B/make_pieceA.py $REF $B/pieceA.diff
reset_tree() { git -C $1 reset -q --hard 297e54fd; git -C $1 clean -fdq -- python/sglang; (cd $1 && git apply $B/patch-PL9q11.used.diff); }
trims() { local t=$1; shift; for s in "$@"; do [[ -f $B/$s.py ]] || continue; echo -n "$s: "; python3 $B/$s.py $t | tail -1; done; }
if [[ $WHICH == a || $WHICH == both ]]; then
  echo "=== PL9q12a"
  reset_tree $S/wt-pl9xa
  (cd $S/wt-pl9xa && patch -p1 -s < $B/pieceB.diff && patch -p1 -s < $B/pieceC1.diff)
  trims $S/wt-pl9xa trim_docs_C1 trim_cuh_A1 trim_a_extra
  $S/rig/build_patch.sh $S/wt-pl9xa $S/patch-PL9q12a.diff
  python3 $B/identity_check_q12.py $REF $S/wt-pl9xa $B/pieceB.diff $B/pieceC1.diff > $B/identity-PL9q12a.txt 2>&1 || true
  tail -1 $B/identity-PL9q12a.txt
fi
if [[ $WHICH == full || $WHICH == both ]]; then
  echo "=== PL9q12"
  reset_tree $S/wt-pl9x
  (cd $S/wt-pl9x && patch -p1 -s < $B/pieceB.diff && patch -p1 -s < $B/pieceC1.diff && patch -p1 -s < $B/pieceA.diff)
  trims $S/wt-pl9x trim_f1 trim_cuh_A trim_cuh_B trim_docs_C1 trim_docs_C2 trim_extra
  $S/rig/build_patch.sh $S/wt-pl9x $S/patch-PL9q12.diff
  python3 $B/identity_check_q12.py $REF $S/wt-pl9x $B/pieceB.diff $B/pieceC1.diff $B/pieceA.diff > $B/identity-PL9q12.txt 2>&1 || true
  tail -1 $B/identity-PL9q12.txt
fi
