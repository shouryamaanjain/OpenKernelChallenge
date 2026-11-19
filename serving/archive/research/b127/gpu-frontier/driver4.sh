#!/usr/bin/env bash
# gpu-frontier driver v4: only after "main: gpu-frontier may resume" in research/b127/STATUS.md. S1 is the main thread's
# now. Slots S2 (kernel benches), S3 (TP1 anatomy), S4 (TP4 anatomy + SP twin), each guarded to end by 23:20 UTC.
cd /home/ubuntu/okc-work/serving
G=research/b127/gpu-frontier
st() { echo "$(date -u +%T) gpu-frontier: $1" >> research/b127/STATUS.md; }
# (resume given by the main thread's message at 22:16 UTC)
st "driver v4 starts: slot S2 queued (kernel benches)"
rig/gpu_slot.sh gf-kbench bash $G/guard.sh 13 bash $G/run_kbench.sh > $G/slot2.out 2>&1
st "slot S2 (kernel benches) exit $?"
st "slot S3 queued (TP1 anatomy)"
rig/gpu_slot.sh gf-tp1 bash $G/guard.sh 15 bash $G/run_tp1.sh > $G/slot3.out 2>&1
st "slot S3 (TP1 anatomy) exit $?"
st "slot S4 queued (TP4 anatomy + SP twin)"
rig/gpu_slot.sh gf-tp4 bash $G/guard.sh 21 bash $G/run_tp4.sh > $G/slot4.out 2>&1
st "slot S4 (TP4 anatomy) exit $?"
st "driver v4 done"
