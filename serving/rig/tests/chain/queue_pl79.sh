#!/usr/bin/env bash
# Queue 73 (after pl72): the Nov 19 candidate's flag set as re-armed at 03:55 (TWO parts, FOUR replica rows): snap-PL9q9
# under its own gating on model -e128b2 at the rig's scale: 8,192-row passes as two 4,096-row parts, lending + pull,
# no tier, FOUR replica rows; BF16 path's threshold and block scaled (RIG_SORT_BF16_MIN=4096 RIG_SORT_BF16_BLOCK=4096),
# in-server comparison on. Rungs of 1, 4 and 8 conversations, 13 turns; first turns 40,000 / 9,000 tokens (remainders
# of one part: 7,232 and 808+ rows).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl81b done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-twoR4 MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=9000 TURNS=13 RUNGS="1 4" CHUNK=8192 NO_HICACHE=1 RUNG_S=2400 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=4096 RIG_SORT_BF16_BLOCK=4096 RIG_BF16_RANDOM=1 RIG_BF16_SORT_CHECK=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 8192 --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 4 > logs/shape-q9-twoR4.out 2>&1
S=logs/shape-snap-PL9q9-twoR4/server.log; O=logs/shape-q9-twoR4.out
chk() { grep -h "$1" $S | grep -o "$2 [0-9.e+-]*" | awk '{print $NF}' | sort -g | sed -n "$3"; }
st "pl79 snap-PL9q9, the re-armed Nov 19 flags at the rig's scale (two 4,096-row parts, FOUR replica rows, lending + pull, no tier), own gating: $(grep -c 'failed=0' $O) of 3 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); pipelined passes $(grep -c 'rig: pipelined pass' $S); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-90); sort checks $(grep -c 'BF16 sort check: rows' $S): equal share $(chk 'sort check: rows' equal 1p)..$(chk 'sort check: rows' equal '$p'), not finite $(grep -h 'BF16 sort check' $S | grep -c 'finite False'); rows of the checked calls: $(grep -h 'BF16 sort check: rows' $S | grep -o 'rows [0-9]*' | sort | uniq -c | awk '{printf "%sx%s ", $1, $3}' | cut -c1-120); $(grep '^rung' $O | sed 's/ (first turn [0-9]*)//' | cut -c1-90 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl79 done"
