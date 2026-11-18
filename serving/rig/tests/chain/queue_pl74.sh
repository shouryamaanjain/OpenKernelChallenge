#!/usr/bin/env bash
# Queue 74 (after pl73; replays only): how low can the pass bound go on PL9q9 before trims come back? The bound is
# 224 KiB a row of the largest pass (7.0 GiB at 32,768 rows, 10.5 GiB under layout D); PL9q9's live peak is 131-192
# KB a row. Replays at the judge's rows (rank 1, whole ladder): the two-part history (tq9) at 7.0 / 6.25 / 5.5 GiB
# (224 / 200 / 176 KiB a row) and the layout-D history (tq9d, 49,152-row passes) at 10.5 / 9.4 / 8.25 GiB.
# A lower bound that keeps the trims rare would hand ~0.75 GiB (two parts) or ~1.1-2.2 GiB (D) back to the reading.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl73 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
rep() {  # history pass-rows bound
  timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$1 --rank 1 --ladder --scale 2 --pass-rows $2 --policy soft:$3 --users 1,4,16,32 --reps 3 > logs/replay-bound-$1-$3.out 2>&1
  echo "bound $3: $(grep -E 'users rep' logs/replay-bound-$1-$3.out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-80)"
}
st "pl74 PL9q9 two-part history, bound 224 / 200 / 176 KiB a row | $(rep tq9 32768 7.0) | $(rep tq9 32768 6.25) | $(rep tq9 32768 5.5)"
st "pl74 PL9q9 layout-D history, bound 224 / 200 / 176 KiB a row | $(rep tq9d 49152 10.5) | $(rep tq9d 49152 9.4) | $(rep tq9d 49152 8.25)"
st "queue pl74 done"
