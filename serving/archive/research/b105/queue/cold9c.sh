#!/usr/bin/env bash
# b105 (main thread, Nov 18): cold-cache start of TONIGHT's tree (snap-PL9q9) with the JUDGE's prefill graph cap
# (PGM=2048) and the tree's own thresholds (SP from 4,096 rows, parts >= 4,096): which kernels are built or first
# loaded while serving? The rig's earlier cold ladders captured graphs to 640 rows only, which leaves the route-row
# expert build (calls above 1,024 rows) to the first large pass; on the judge it should be built at graph capture.
# Layout: -e128b2 (lending at TP4, BF16 experts in two layers), 12,288-row passes as three 4,096-row parts (tonight's
# structure at a quarter of the rows), lending + pull, no replica rows; the by-expert BF16 path forced from 4,096
# rows (the judge's 16,384-row parts take it; the tree's threshold is 8,192). Rungs of 1 and 4 conversations x 3
# turns; first turns 40,000 (12,288 x 3 + a 3,136-row eager non-SP pass) and 9,000.
# Must: route_rows at ready; no sglang JIT module and no qk-norm Triton variant new in a rung.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
COLD=1 TAG=-cold9c MODEL=-e128h64bl KV=20000 PGM=2048 FIRST1=20000 FIRST4=6000 TURNS=3 RUNGS="1 4" CHUNK=8192 NO_HICACHE=1 RUNG_S=2400 READY_S=2400 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_SORT_BF16_MIN=4096 RIG_SORT_BF16_BLOCK=4096 RIG_BF16_RANDOM=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 8192 --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull \
  > logs/shape-snap-PL9q9-cold9c.out 2>&1
N=shape-snap-PL9q9-cold9c; S=logs/$N/server.log; O=logs/shape-snap-PL9q9-cold9c.out
python3 /home/ubuntu/okc-work/serving/research/b104/cold_report.py logs/$N > logs/$N/cold-report.txt 2>&1
st "b105-cold9c snap-PL9q9 cold start with the judge's graph cap (PGM=2048, 8,192-row passes as TWO 4,096-row parts to fit the card, -e128h64bl, lending + pull): $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); $(grep -a 'GPU MiB per rank at ready' $O | cut -c1-90); $(tr '\n' ';' < logs/$N/cold-report.txt | cut -c1-900)"
./ctl.sh stop > /dev/null 2>&1
st "b105-cold9c done"
