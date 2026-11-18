#!/usr/bin/env bash
# Queue 52 (after pl51): wt-pl9q6 under its OWN gating (the lending flag; pl50 / pl51 forced the path with a shim
# because their model has 16 experts per rank). Model -e128b2 (new: 128 experts = 32 per rank at TP4, BF16 first +
# last layer), the Nov 19 flag set at the rig's scale: 8,196-row passes as three staggered 2,732-row parts, two
# replica rows, lending + pull, no host tier; the BF16 path's row threshold lowered to the rig's parts
# (RIG_SORT_BF16_MIN=2048, nothing else forced), N(0, 0.02) BF16 weights, comparison with the fused call on rank 0.
# Shows: lending (NVFP4 layers) and the sorted BF16 path (layers 0 and 4) in the same passes, over 1- and 4-user
# rungs with decode replicas, without an error or a stall.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl51 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/wt-pl9q6
TAG=-q6s1r MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=8196 NO_HICACHE=1 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_BF16_RANDOM=1 RIG_BF16_SORT_CHECK=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 2 > logs/shape-q6-s1r.out 2>&1
S=logs/shape-wt-pl9q6-q6s1r/server.log; O=logs/shape-q6-s1r.out
chk() { grep -h 'BF16 sort check' $S | grep -o "$1 [0-9.e+-]*" | awk '{print $NF}' | sort -g | sed -n "$2"; }
st "pl52 wt-pl9q6 under its own gating (model -e128b2, 32 experts per rank), judge shape, three staggered 2,732-row parts + two replica rows + lending + pull, no host tier: $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); tracebacks $(grep -c Traceback $S); trims $(grep -c 'rig: cache trim' $S); $(grep 'GPU MiB per rank at' $O | cut -c1-110); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-100); sort checks $(grep -c 'BF16 sort check' $S): equal share $(chk equal 1p)..$(chk equal '$p'), largest ulp $(chk 'max ulp' '$p'), not finite $(grep -h 'BF16 sort check' $S | grep -c 'finite False'), mean |value| $(chk 'value|' 1p)..$(chk 'value|' '$p'); on N(0, 1) inputs: $(grep -h 'sort check on N(0, 1) inputs' $S | sed 's/^.*inputs: //' | cut -c1-110 | tr '\n' ';'); inputs: $(grep -h 'sort check input' $S | head -2 | sed 's/^.*check input: //' | cut -c1-130 | tr '\n' ';'); rows of the checked calls: $(grep -h 'BF16 sort check' $S | grep -o 'rows [0-9]*' | sort | uniq -c | awk '{printf "%sx%s ", $1, $3}' | cut -c1-120); $(grep '^rung' $O | cut -c1-110 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl52 done"
