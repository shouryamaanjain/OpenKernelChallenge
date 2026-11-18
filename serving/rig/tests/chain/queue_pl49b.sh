#!/usr/bin/env bash
# Queue 49b (after pl49, before pl43): calibration replays at the judge's rows of what a CHECK sees (a fresh server,
# one load): PL5-like (recorded PL9q1 history, no bound) at 32 users = the judge's PL5 check that read +1.4 GB; the
# armed PL9q1 and the four-slice tree under the tree's bound at 32, 16 and 4 users.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl49 done" logs/chain-pl.status 2> /dev/null; do sleep 15; done
./ctl.sh stop > /dev/null 2>&1 || true
one() {  # tag policy users reps
  timeout 600 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$1 --rank 1 --ladder --scale 2 --policy $2 --users $3 --reps $4 > logs/replay-$1-fresh-$2-u$3.out 2>&1
  echo "$1 $2 fresh $3 users x$4: $(grep -E 'users rep' logs/replay-$1-fresh-$2-u$3.out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)"
}
st "pl49b fresh-server replays at the judge's rows | $(one tq1 none 32 1) | $(one tq1 soft:7.0 32 1) | $(one tq4h soft:7.0 32 1) | $(one tq4h soft:7.0 16 3) | $(one tq4h soft:7.0 4 3) | $(one tq1 soft:7.0 16 3) | $(one tq1 soft:7.0 4 3) | $(one tq1 none 16 3) | $(one tq1 none 4 3)"
st "queue pl49b done"
