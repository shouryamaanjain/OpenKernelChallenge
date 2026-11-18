#!/usr/bin/env bash
# Queue 48b (after pl48, before pl49): replays of the two recorded histories from a rank WITHOUT the slice check
# (rank 0 of the four-slice run reran every BF16 call whole for the comparison, so its history holds the full
# scratch): judge-like ladder at the judge's rows under the tree's bound (soft:7.0), under the bound that
# max-prefill-tokens=49152 would give (soft:10.5), and with no bound.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl48 done" logs/chain-pl.status 2> /dev/null; do sleep 15; done
./ctl.sh stop > /dev/null 2>&1 || true
for tag in tq4h tq1; do
  for pol in soft:7.0 soft:10.5 none; do  # one policy per process
    timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$tag --rank 1 --ladder --scale 2 --policy $pol > logs/replay-$tag-r1-$pol.out 2>&1
    st "pl48b replay of $tag (rank 1) at the judge's rows, $pol: $(grep -E '32 users rep 3|16 users rep 3| 4 users rep 3| 1 users rep 3' logs/replay-$tag-r1-$pol.out | sed 's/ large passes; reserved [0-9.]* GiB//; s/over the first pass.s start/over start/; s/, allocated [0-9.]*//' | cut -c1-130 | tr '\n' ';')"
  done
done
st "queue pl48b done"
