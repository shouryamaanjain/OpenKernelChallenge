#!/usr/bin/env bash
# ladder (b127): two extra real-weights turns on the ARMED PL9q31 tree, as research/b125/chain31.sh step 4, one GPU slot
# each, in sequence. The second is skipped if it cannot start by 22:50 UTC.
cd /home/ubuntu/okc-work/serving
L=research/b127/ladder/run_aab31bc.log
echo "$(date -u +%T) queue aab31b (t00239/010)" >> $L
TREE_C=/work/serving/research/b125/q31/tree-cand31/python BUDGET=1560 rig/gpu_slot.sh b125-aab31b bash research/b118/aab.sh t00239/010 W,A,B aab31b-cand31 > rig/logs/b125-31-aabb.out 2>&1
echo "$(date -u +%T) aab31b slot rc $? runs $(cat research/b118/aab31b-cand31/runs.jsonl 2>/dev/null | wc -l)" >> $L
if (( $(date -u +%s) > $(date -u -d '22:50' +%s) )); then
  echo "$(date -u +%T) aab31c SKIPPED: past 22:50 before it could queue" >> $L
  exit 0
fi
echo "$(date -u +%T) queue aab31c (t00209/013), start deadline 22:50" >> $L
# gpu_slot.sh waits on the lock without a timeout: guard the start time inside the slot.
TREE_C=/work/serving/research/b125/q31/tree-cand31/python BUDGET=1560 rig/gpu_slot.sh b125-aab31c bash -c '
  if (( $(date -u +%s) > $(date -u -d "22:50" +%s) )); then echo "aab31c: lock taken after 22:50, not started"; exit 9; fi
  exec bash research/b118/aab.sh t00209/013 W,A,B aab31c-cand31' > rig/logs/b125-31-aabc.out 2>&1
echo "$(date -u +%T) aab31c slot rc $? runs $(cat research/b118/aab31c-cand31/runs.jsonl 2>/dev/null | wc -l)" >> $L
