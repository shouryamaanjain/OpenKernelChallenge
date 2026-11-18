#!/usr/bin/env bash
# b105 (run inside rig/gpu_slot.sh): the one layout x rows combination of the Nov 20 rules that has not run on the
# final tree: TWO parts with FOUR (then three) replica rows. snap-PL9q12, -e128-real, 6,144-row passes as two
# 3,072-row parts, lending + pull, rungs of 1 / 4 / 16 conversations x 4 turns x 220 tokens (builder 2's rep rung
# with the two-part layout).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
export RIG_LAZY=1
T=/work/serving/snap-PL9q12
for R in 4 3; do
  ./ctl.sh stop > /dev/null 2>&1 || true
  N=shape-snap-PL9q12-two$R; O=logs/$N.out; S=logs/$N/server.log
  LOAD_FORMAT=auto TAG=-two$R MODEL=-e128-real KV=60000 PGM=640 FIRST1=12000 FIRST4=2500 TURNS=4 RUNGS="1 4 16" CHUNK=6144 NO_HICACHE=1 RUNG_S=2400 \
    EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024" \
    tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 6144 --layernorm-sp-pipeline-part-tokens 3072 \
    --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas $R > $O 2>&1
  st "b105-two$R snap-PL9q12 TWO parts (6,144-row passes as 2 x 3,072) + $R replica rows, lending + pull, rungs 1/4/16 x 4 turns x 220: $(grep -c 'failed=0' $O) of 3 rungs clean; $(grep '^rung' $O | sed 's/ (first turn [0-9]*)//' | cut -c1-90 | tr '\n' ';') hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); $(grep -a 'GPU MiB per rank at ready' $O | cut -c1-90); passes by hand-overs: $(grep -a 'pipelined pass' $S | grep -o 'hand-overs [0-9]*' | sort | uniq -c | tr '\n' ' ' | cut -c1-80); lending: $(grep -ah 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-90)"
done
./ctl.sh stop > /dev/null 2>&1
st "b105-two done"
