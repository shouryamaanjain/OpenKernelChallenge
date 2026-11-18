#!/usr/bin/env bash
# Queue 58 (after pl46): wt-pl9q10 = wt-pl9q9 + the halves rule (a one-part pass runs as two halves; the rule's code
# equals PL9q3's by AST), for Nov 19 / 20 if tonight's host cost allows halves. Under its own gating on model
# -e128b2 with the Nov 19 flag set at the rig's scale (8,196-row passes as three 2,732-row parts, two replica rows,
# lending + pull, no tier; BF16 path's threshold and block scaled: RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048),
# with the in-server comparison. First turns of 40,000 / 8,000 tokens leave one-part remainders that run as halves.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl46 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/wt-pl9q10
TAG=-q10s1r MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=8196 NO_HICACHE=1 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_BF16_SORT_CHECK=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 2 > logs/shape-q10-s1r.out 2>&1
S=logs/shape-wt-pl9q10-q10s1r/server.log; O=logs/shape-q10-s1r.out
chk() { grep -h "$1" $S | grep -o "$2 [0-9.e+-]*" | awk '{print $NF}' | sort -g | sed -n "$3"; }
st "pl58 wt-pl9q10 (q9 + halves) under its own gating (model -e128b2), judge shape, three staggered 2,732-row parts + two replica rows + lending + pull, no host tier: $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-100); pipelined passes by parts: $(grep -h 'rig: pipelined pass' $S | grep -o '[0-9]* hand-overs' | sort | uniq -c | sort -rn | head -4 | awk '{printf "%sx(%s hand-overs) ", $1, $2}'); sort checks $(grep -c 'BF16 sort check: rows' $S): equal share $(chk 'sort check: rows' equal 1p)..$(chk 'sort check: rows' equal '$p'), not finite $(grep -h 'BF16 sort check' $S | grep -c 'finite False'); $(grep '^rung' $O | cut -c1-110 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl58 done"
