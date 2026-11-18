#!/usr/bin/env bash
# Queue 22 (after pl21): does LIVE memory grow per pipelined pass when lending is on? snap-PL5 (the scored tree, no
# trim), judge shape with lending + pipeline (16,384-row passes in two halves: what the card holds), shim
# RIG_PASS_MEM=1: bytes kept after each large pass and reserved bytes, in order. Then the same on snap-PL5m.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl21 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
for T in PL5 PL5m; do
  TAG=-lm KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_PASS_MEM=1 RIG_PASS_MEM_ROWS=2048 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh /work/serving/snap-$T --layernorm-sp-lend-experts \
    --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-$T-lm.out 2>&1
  S=logs/shape-snap-$T-lm/server.log
  st "pl22 $T judge shape with lending + pipeline under the memory probe: $(grep -c 'failed=0' logs/shape-$T-lm.out) of 2 rungs clean; large passes $(( $(grep -c 'rig: pass mem' $S) / 4 )); reserved GiB after the first / the last pass: $(grep -h 'rig: pass mem' $S | sed -E 's/.*reserved now ([0-9.]+) GiB.*/\1/' | sed -n '1p;$p' | tr '\n' ' '); largest kept GiB $(grep -h 'rig: pass mem' $S | sed -E 's/.*kept ([0-9.]+), reserved.*/\1/' | sort -g | tail -1); trims $(grep -c 'rig: idle cache trim' $S)"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl22 done"
