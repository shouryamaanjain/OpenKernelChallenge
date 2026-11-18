#!/usr/bin/env bash
# Queue 48 (after pl47, before pl43; decides tonight's candidate). pl47-1 showed that on a model with BF16 first +
# last layers the allocator cache sits AT the pass bound in both PL9q1 (one BF16 call per part: ~1.1 trims per pass)
# and the two-slice tree (~0.7 trims per pass), with the same peak (bound + the taps block): the pass's set of block
# sizes (BF16 scratch + taps + the rest), not its simultaneous need, is what must fit the budget. Four slices per
# part (snap-PL9q4: _SCRATCH_ROWS = 4096; here snap-PL9q4h with 2,048 at half the judge's part size) should fit.
#   0. bench, one rank: slices of at most 4,096 rows with the tree's rule (time, peak, bit-identity).
#   1. -e64b2 (BF16 first + last layer), TP4, 16,384-row passes as two 8,192-row parts, no tier, pull, allocation
#      history recorded: snap-PL9q1 against snap-PL9q4h (four 2,048-row slices per part): trims, peak reserved.
#   2. replay of both recordings as a judge-like ladder at twice the size (the judge's rows) under the tree's bound
#      (soft:7.0) and with no bound: trims and peak reserved in the judge's GiB.
#   3. tree pair snap-PL9q1 / snap-PL9q4 (the tree to submit) on real-like weights with a BF16 layer, 24,576-row
#      passes as two 12,288-row parts (three 4,096-row slices): bit-identical expected.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
mem() {  # tree tag
  docker exec okc-serve rm -rf /work/serving/rig/alloc/$2
  PLAN="1:58000:3:753:0 4:10000:3:753:0" MODEL=-e64b2 KV=70000 CHUNK=16384 RUNG_S=1200 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_BF16_SLICE_CHECK=1 RIG_ALLOC_TRACE=/work/serving/rig/alloc/$2" \
    tests/varied_mem.sh $1 $2 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-$2.out 2>&1
  local S=logs/varied-$(basename $1)-$2/server.log O=logs/varied-$2.out
  st "pl48-1 $(basename $1), BF16 first + last layers, two 8,192-row parts (no tier, pull; history recorded): rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); trims $(grep -c 'rig: cache trim' $S) on 4 ranks over $(grep -h 'seg map' $S | grep -o 'seg map [0-9]*' | awk '{print $3}' | sort -n | tail -1) passes; peak reserved $(grep -o 'peak [0-9.]*' $S | awk '{print $2}' | sort -n | tail -1) GiB against first-pass $(grep -o 'first-pass segments [0-9]* = [0-9.]* GiB' $S | head -1 | awk '{print $5}') GiB; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); BF16 slice checks equal $(grep -c 'BF16 slice check.*equal True' $S), not equal $(grep -c 'BF16 slice check.*equal False' $S) $(grep -h 'BF16 slice check' $S | sed 's/^.*rows/rows/' | sort | uniq -c | sort -rn | head -3 | cut -c1-90 | tr '\n' ';')"
}
mem /work/serving/snap-PL9q1 tq1
mem /work/serving/snap-PL9q4h tq4h
./ctl.sh stop > /dev/null 2>&1
for tag in tq1 tq4h; do
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$tag --ladder --scale 2 --policy soft:7.0 --policy none > logs/replay-$tag.out 2>&1
  st "pl48-2 replay of $tag as a judge-like ladder at the judge's rows: $(grep -v '^templates\|^$' logs/replay-$tag.out | tail -8 | cut -c1-200 | tr '\n' ';')"
done
PLAN="1:58000:2:753:0 2:20000:2:753:0" MODEL=-e64b2 KV=110000 CHUNK=24576 RUNG_S=1200 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_BF16_SLICE_CHECK=1" \
  tests/varied_mem.sh /work/serving/snap-PL9q4 sub --layernorm-sp-pipeline-part-tokens 12288 --layernorm-sp-pipeline-pull > logs/varied-sub.out 2>&1
S=logs/varied-snap-PL9q4-sub/server.log; O=logs/varied-sub.out
st "pl48-3 snap-PL9q4 (THE TREE TO SUBMIT, slices of at most 4,096 rows), BF16 first + last layers, 24,576-row passes as two 12,288-row parts (0.75 of the judge; bound 5.25 GiB): rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); trims $(grep -c 'rig: cache trim' $S) on 4 ranks over $(grep -h 'seg map' $S | grep -o 'seg map [0-9]*' | awk '{print $3}' | sort -n | tail -1) passes; peak reserved $(grep -o 'peak [0-9.]*' $S | awk '{print $2}' | sort -n | tail -1) GiB against first-pass $(grep -o 'first-pass segments [0-9]* = [0-9.]* GiB' $S | head -1 | awk '{print $5}') GiB; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); BF16 slice checks equal $(grep -c 'BF16 slice check.*equal True' $S), not equal $(grep -c 'BF16 slice check.*equal False' $S) $(grep -h 'BF16 slice check' $S | sed 's/^.*rows/rows/' | sort | uniq -c | sort -rn | head -4 | cut -c1-90 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl48 done"
