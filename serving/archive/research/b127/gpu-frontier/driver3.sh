#!/usr/bin/env bash
# gpu-frontier driver v3 (21:56 UTC): v2 was killed with its slot at 21:54 (agent harness); detached with setsid now.
cd /home/ubuntu/okc-work/serving
G=research/b127/gpu-frontier
st() { echo "$(date -u +%T) gpu-frontier: $1" >> research/b127/STATUS.md; }
rig/gpu_slot.sh b125-scores-c-finish bash $G/s1_finish.sh > $G/slot1-finish.out 2>&1
line=$(grep -a "^b125-scores c tree-cand31" rig/logs/chain-pl.status | tail -1 | cut -c1-900)
st "slot S1 finished (tree-cand31): ${line:-NO STATUS LINE}"
st "slot S2 queued (kernel benches)"
rig/gpu_slot.sh gf-kbench bash $G/guard.sh 13 bash $G/run_kbench.sh > $G/slot2.out 2>&1
st "slot S2 (kernel benches) exit $?"
st "slot S3 queued (TP1 anatomy)"
rig/gpu_slot.sh gf-tp1 bash $G/guard.sh 15 bash $G/run_tp1.sh > $G/slot3.out 2>&1
st "slot S3 (TP1 anatomy) exit $?"
st "slot S4 queued (TP4 anatomy + SP twin)"
rig/gpu_slot.sh gf-tp4 bash $G/guard.sh 21 bash $G/run_tp4.sh > $G/slot4.out 2>&1
st "slot S4 (TP4 anatomy) exit $?"
st "driver v3 done"
