#!/usr/bin/env bash
# Queue 32 (after pl31): snap-PL9p with two decode replica rows on a judge shape the card holds (pl25-2 ran out of
# memory on the rig: four ranks at 19.7-19.85 GiB with the 95,000-token pool, 0.9 GiB free, 1.25 GiB asked):
# first turn 40,000 tokens, 6 turns, pool 52,000 tokens; lending + pull, two 8,192-row parts per 16,384-row pass.
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl31 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
TAG=-r3 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 2 > logs/shape-PL9p-r3.out 2>&1
S=logs/shape-snap-PL9p-r3/server.log
st "pl32 PL9p judge shape with two replica rows (40,000-token first turn, 6 turns): $(grep -c 'failed=0' logs/shape-PL9p-r3.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); $(grep 'GPU MiB per rank at ready' logs/shape-PL9p-r3.out | cut -c1-80); $(grep 'rung' logs/shape-PL9p-r3.out | cut -c1-100 | tr '\n' ';') replica lines: $(grep -c -i 'replica' $S)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl32 done"
