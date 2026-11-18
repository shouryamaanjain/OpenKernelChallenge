#!/usr/bin/env bash
# Queue 66 (after pl65): a gap in the Nov 19 candidate's runs: an UNPIPELINED one-part eager SP pass under the tree's
# own gating (lending on the NVFP4 layers + the by-expert BF16 path in the same whole pass). On the judge this is a
# lone prompt's remainder (74,160 = 2 x 32,768 + 8,624 rows: every first turn at 1 user, a load no check covers).
# Rig scale: first turn 37,184 = 4 x 8,196 + 4,400 rows; 4,400 rows stay one part (2,732 + 1,668 < the minimum).
# snap-PL9q9, model -e128b2, the Nov 19 flag set, 1- and 4-user rungs (4 x 9,296 = 4 x 8,196 + 4,400), comparison on.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl65 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-q9one MODEL=-e128b2 KV=52000 PGM=640 FIRST1=37184 FIRST4=9296 TURNS=4 CHUNK=8196 NO_HICACHE=1 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_BF16_SORT_CHECK=1 RIG_LOG_LENDING=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 2 > logs/shape-q9one.out 2>&1
S=logs/shape-snap-PL9q9-q9one/server.log; O=logs/shape-q9one.out
chk() { grep -h "$1" $S | grep -o "$2 [0-9.e+-]*" | awk '{print $NF}' | sort -g | sed -n "$3"; }
st "pl66 snap-PL9q9 own gating with one-part remainders (4,400 rows, unpipelined): $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); passes: $(grep 'prefill batch sizes seen' $O | sed 's/^.*: //' | cut -c1-160); pipelined passes $(grep -c 'rig: pipelined pass' $S); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-100); sort checks $(grep -c 'BF16 sort check: rows' $S): equal share $(chk 'sort check: rows' equal 1p)..$(chk 'sort check: rows' equal '$p'), not finite $(grep -h 'BF16 sort check' $S | grep -c 'finite False'); rows of the checked calls: $(grep -h 'BF16 sort check: rows' $S | grep -o 'rows [0-9]*' | sort | uniq -c | awk '{printf "%sx%s ", $1, $3}' | cut -c1-140); $(grep '^rung' $O | cut -c1-100 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl66 done"
