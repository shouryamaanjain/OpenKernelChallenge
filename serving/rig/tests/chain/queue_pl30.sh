#!/usr/bin/env bash
# Queue 30 (after pl29): cold kernel cache on snap-PL9p (as on the judge, where every start is cold): which files
# appear in the cache WHILE SERVING the 1- and 4-user rungs, against the same run of snap-PL5 (pl10-2: the experts'
# route_rows build, an artifact of the rig's 640-row prefill graphs, and six Triton variants that stock builds at
# the same moments). Anything else would be a first-use build that tonight's ladder meets mid-run.
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl29 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
TAG=-cold COLD=1 KV=95000 PGM=640 FIRST4=10000 CHUNK=8192 EXTRA_ENV="RIG_LOG_PIPELINE=1" RIG_LAZY=0 tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull > logs/shape-PL9p-cold.out 2>&1
N=logs/shape-snap-PL9p-cold; O=logs/shape-snap-PL5-plcold
names() { sed 's|^\./||; s|/build-[0-9a-f]*.*||; s|/[^/]*$||' "$@" | sort -u; }
new_ready=$(comm -13 <(names $O/cache-ready.txt) <(names $N/cache-ready.txt) | grep -c .)
mid9=$(comm -13 <(sort $N/cache-ready.txt) <(sort $N/cache-c4.txt) | names | grep -v triton | tr '\n' ' ' | cut -c1-300)
mid5=$(comm -13 <(sort $O/cache-ready.txt) <(sort $O/cache-c4.txt) | names | grep -v triton | tr '\n' ' ' | cut -c1-300)
st "pl30 PL9p cold cache, judge shape (lending + pull, two parts, eager loading): $(grep -c 'failed=0' logs/shape-PL9p-cold.out) of 2 rungs clean; OOM $(grep -c OutOfMemory $N/server.log); files at ready $(grep -c . $N/cache-ready.txt) (PL5 $(grep -c . $O/cache-ready.txt)), kernel directories at ready that PL5 lacks: $new_ready; built while serving, not Triton: [$mid9] (PL5: [$mid5]); Triton directories built while serving: $(comm -13 <(sort $N/cache-ready.txt) <(sort $N/cache-c4.txt) | grep triton | names | grep -c .) (PL5 $(comm -13 <(sort $O/cache-ready.txt) <(sort $O/cache-c4.txt) | grep triton | names | grep -c .))"
./ctl.sh stop > /dev/null 2>&1
st "queue pl30 done"
