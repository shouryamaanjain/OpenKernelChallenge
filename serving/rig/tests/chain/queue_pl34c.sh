#!/usr/bin/env bash
# The cold-cache run of queue pl34 (item 2), on its own and FIRST: it matters for the Nov 18 scored run (a kernel
# compiled inside a timed pass costs seconds of TTFT). PL9p, judge shape, lending + pull, two parts, eager loading,
# empty cache home; 40,000-token first turn, 6 turns, 52,000-token pool.
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
TAG=-cold2 COLD=1 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=8192 EXTRA_ENV="RIG_LOG_PIPELINE=1" RIG_LAZY=0 tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull > logs/shape-PL9p-cold2.out 2>&1
N=logs/shape-snap-PL9p-cold2; O=logs/shape-snap-PL5-plcold
names() { sed 's|^\./||; s|/build-[0-9a-f]*.*||; s|/[^/]*$||' "$@" | sort -u; }
mid9=$(comm -13 <(sort $N/cache-ready.txt) <(sort $N/cache-c4.txt) | names | grep -v triton | tr '\n' ' ' | cut -c1-300)
mid5=$(comm -13 <(sort $O/cache-ready.txt) <(sort $O/cache-c4.txt) | names | grep -v triton | tr '\n' ' ' | cut -c1-300)
st "pl34c PL9p cold cache, judge shape (lending + pull, two parts, eager loading, 52,000-token pool): $(grep -c 'failed=0' logs/shape-PL9p-cold2.out) of 2 rungs clean; OOM $(grep -c OutOfMemory $N/server.log); built while serving, not Triton: [$mid9] (PL5: [$mid5]); $(grep 'new cache files' logs/shape-PL9p-cold2.out | cut -c1-200 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl34c done"
