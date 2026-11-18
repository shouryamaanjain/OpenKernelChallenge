#!/usr/bin/env bash
# Queue 47 (after pl37, BEFORE pl43; decides tonight's candidate and memory gate): the two BF16 expert layers (0 and
# 61 of the real model) run stock's Triton experts, whose scratch is 256 KiB per row of the part (4.0 GiB per 16,384
# rows); no rig model behind the pass bound has such a layer (idea round of Nov 17, research/ideas.md). On the judge
# the last layer's scratch of the second part overlaps the pass's taps + hidden blocks: ~9 GiB against a 7.0 GiB
# bound = a trim in every pass and a memory reading ~2 GB above the estimate.
#   0. bench (one process): one rank's BF16 experts at 16,384 / 10,928 / 8,192 rows as one call and as even slices
#      of >= 4,096 rows: time, peak allocation, bit-identity.
#   1. model -e64b2 (BF16 experts in the first AND last layer), TP4, 16,384-row passes as two 8,192-row parts (half
#      the judge's sizes: everything scales with rows), tonight's flags: snap-PL9q1 against wt-pl9q4 (= PL9q1 + the
#      sliced call): trims, peak reserved.
#   2. tree pair PL9q1 / wt-pl9q4 on real-like weights with a BF16 layer (-e64b-real): bit-identical expected.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
mem() {  # tree tag
  PLAN="1:58000:3:753:0 4:10000:3:753:0" MODEL=-e64b2 KV=70000 CHUNK=16384 RUNG_S=1000 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" \
    tests/varied_mem.sh $1 $2 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-$2.out 2>&1
  local S=logs/varied-$(basename $1)-$2/server.log O=logs/varied-$2.out
  st "pl47-1 $(basename $1) on a model with BF16 first + last layers (two 8,192-row parts, no tier, pull, no lending: 16 experts per rank): rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); trims $(grep -c 'rig: cache trim' $S) in $(grep -c 'rig: pipelined pass' $S) pipelined-pass lines; peak reserved $(grep -o 'peak [0-9.]*' $S | awk '{print $2}' | sort -n | tail -1) GiB (first-pass reserved $(grep -o 'first-pass segments [0-9]* = [0-9.]* GiB' $S | head -1 | awk '{print $5}')); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); $(grep 'GPU MiB per rank at' $O | cut -c1-90); $(grep '^rung' $O | sed 's/^.*GPU MiB per rank/after rung: MiB/' | cut -c1-60 | tr '\n' ';'); bounds $(grep -h 'rig: cache trim' $S | sed 's/^.*rig: //' | sort | uniq -c | sort -rn | head -3 | cut -c1-110 | tr '\n' ';')"
}
mem /work/serving/snap-PL9q1 bfq1
mem /work/serving/wt-pl9q4 bfq4
D=/work/serving/rig/hid
env MAX_TOTAL_TOKENS=40000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=16384 PGM=640 TAG=-q4 \
  EXTRA_ENV_BOTH="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" \
  FLAGS_MORE="--max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e64b-real /work/serving/snap-PL9q1 /work/serving/wt-pl9q4 16384,12300,9000,300 24 > logs/q4.out 2>&1
st "pl47-2 PL9q1 against wt-pl9q4 (sliced BF16 call), real-like weights with a BF16 layer, two 8,192-row parts (bit-identical expected): $(docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/sppair-tp4-e64b-real-q4-a $D/sppair-tp4-e64b-real-q4-b 2>&1 | tr '\n' ';' | cut -c1-420) | $(grep -E 'greedy prefix|^PASS|^FAIL' logs/q4.out | tr '\n' ';' | cut -c1-200) | trims a/b $(grep -c 'rig: cache trim' logs/sppair-tp4-e64b-real-q4/server-a.log)/$(grep -c 'rig: cache trim' logs/sppair-tp4-e64b-real-q4/server-b.log); exceptions a/b $(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e64b-real-q4/server-a.log)/$(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e64b-real-q4/server-b.log); $(tail -1 logs/q4.out | cut -c1-40)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl47 done"
