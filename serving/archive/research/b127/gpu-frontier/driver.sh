#!/usr/bin/env bash
# gpu-frontier driver v2 (Nov 19 19:35 UTC; v1 targeted tree-cand27, which the main thread declared RED at 19:21).
# Waits for rig/logs/gpu-critical.flag to disappear, then queues GPU slots through rig/gpu_slot.sh, each guarded to end
# by 23:20 UTC (guard.sh checks when the slot actually starts). Status lines -> research/b127/STATUS.md.
#   S1 b125-scores c (cross-rank lattice identity, REAL acceptance) on the tree named in the newest research/b127/GO-q*
#      file ("Tree (host): ..."); runs as soon as such a file exists (checked before each slot); if none by the last
#      check, on tree-cand26 (the fallback candidate)                                                      ~15 min
#   S2 kernel benches (verify-attention tiles for row pooling, expert op at judge-rank routes)            ~7 min
#   S3 TP1 anatomy (nsys)                                                                                  ~12 min
#   S4 TP4 anatomy + SP twin (nsys)                                                                        ~18 min
cd /home/ubuntu/okc-work/serving
G=research/b127/gpu-frontier
st() { echo "$(date -u +%T) gpu-frontier: $1" >> research/b127/STATUS.md; }
pick_tree() {
  local f t
  # GO-q<N> files only (no suffix: "GO-q27.withdrawn-1921" must not count); the highest N = the latest candidate
  f=$(ls research/b127/GO-q* 2> /dev/null | grep -E '/GO-q[0-9]+[a-z]?$' | sort -V | tail -1)
  [[ -z $f ]] && return 0
  t=$(grep -oE 'Tree( \(host\))?: *[^ ]+' "$f" | head -1 | sed -E 's/Tree( \(host\))?: *//')
  [[ -z $t ]] && return 0
  [[ $t == /* ]] || t=/home/ubuntu/okc-work/serving/$t
  [[ -d $t/python/sglang ]] || return 0
  echo "${t/\/home\/ubuntu\/okc-work\//\/work\/}"
}
S1_DONE=0
run_s1() {  # $1 = tree (container path)
  local t=$1 name line rc
  name=$(basename $t)
  st "slot S1 queued: b125-scores c on $name (GO file: $(ls research/b127/GO-q* 2> /dev/null | grep -E '/GO-q[0-9]+[a-z]?$' | sort -V | tail -1))"
  rig/gpu_slot.sh b125-scores-c bash $G/guard.sh 22 bash research/b125/pair_scores.sh c $t > $G/slot1-$name.out 2>&1
  rc=$?
  line=$(grep -a "^b125-scores c $name" rig/logs/chain-pl.status | tail -1 | cut -c1-700)
  st "slot S1 (b125-scores c, $name) exit $rc: ${line:-NO STATUS LINE}"
  if ! grep -q "SCORES ACROSS RANKS: ALL BIT-IDENTICAL" <<< "$line" || ! grep -q "ALL IDENTICAL" <<< "$line"; then
    st "ATTENTION main thread: b125-scores c on $name is NOT an all-identical result (or did not run): rig/logs/chain-pl.status, $G/slot1-$name.out"
  fi
  S1_DONE=1
}
maybe_s1() {
  [[ $S1_DONE == 1 ]] && return
  local t; t=$(pick_tree); [[ -z $t ]] && return
  if grep -aq "^b125-scores c $(basename $t):" rig/logs/chain-pl.status; then  # someone already ran it on this tree
    st "S1 skipped: rig/logs/chain-pl.status already has 'b125-scores c $(basename $t)': $(grep -a "^b125-scores c $(basename $t):" rig/logs/chain-pl.status | tail -1 | cut -c1-300)"
    S1_DONE=1; return
  fi
  run_s1 $t
}
until [[ ! -e rig/logs/gpu-critical.flag ]]; do sleep 30; done
st "flag gone at $(date -u +%T); driver v2 starts"
maybe_s1
st "slot S2 queued (kernel benches)"
rig/gpu_slot.sh gf-kbench bash $G/guard.sh 13 bash $G/run_kbench.sh > $G/slot2.out 2>&1
st "slot S2 (kernel benches) exit $?"
maybe_s1
st "slot S3 queued (TP1 anatomy)"
rig/gpu_slot.sh gf-tp1 bash $G/guard.sh 15 bash $G/run_tp1.sh > $G/slot3.out 2>&1
st "slot S3 (TP1 anatomy) exit $?"
maybe_s1
[[ $S1_DONE == 1 ]] || run_s1 /work/serving/research/b119/tree-cand26
st "slot S4 queued (TP4 anatomy + SP twin)"
rig/gpu_slot.sh gf-tp4 bash $G/guard.sh 21 bash $G/run_tp4.sh > $G/slot4.out 2>&1
st "slot S4 (TP4 anatomy) exit $?"
st "driver done"
