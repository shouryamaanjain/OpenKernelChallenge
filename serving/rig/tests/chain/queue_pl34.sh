#!/usr/bin/env bash
# Queue 34 (after pl33): two reruns with corrected set-ups.
#   1. pl31-2 again: three staggered parts on real-like weights + lending, with prompt lengths whose passes line up
#      on both sides (6,200 = 6,144 + 56 and 12,350 = 2 x 6,144 + 62: side a chunks of 2,048, side b three 2,048-row
#      parts per 6,144-row pass; a lending plan depends on its pass's rows, so the passes must hold the same rows).
#      pl31-2's first pass WAS bit-identical; its later dumps compared passes of different composition.
#   2. pl30 again: PL9p cold kernel cache with a pool the card holds beside eager loading (40,000-token first turn,
#      6 turns, 52,000-token pool).
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl33 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cmp() { docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$1-a $D/$1-b 2>&1 | tr '\n' ';' | cut -c1-420; }
env MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=2048 PGM=640 TAG=-t3 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" \
  FLAGS_MORE_B="--chunked-prefill-size 6144 --max-prefill-tokens 6144 --layernorm-sp-pipeline-part-tokens 2048 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 6200,12350 24 > logs/t3.out 2>&1
st "pl34-1 PL9p three staggered parts, real-like weights + lending, passes lined up, trims forced (bit-identical expected): $(cmp sppair-tp4-e128-real-t3) | greedy $(grep 'greedy prefix' logs/t3.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| exceptions b $(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128-real-t3/server-b.log), OOM b $(grep -c OutOfMemory logs/sppair-tp4-e128-real-t3/server-b.log)"
unset RIG_LAZY
TAG=-cold2 COLD=1 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=8192 EXTRA_ENV="RIG_LOG_PIPELINE=1" RIG_LAZY=0 tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull > logs/shape-PL9p-cold2.out 2>&1
N=logs/shape-snap-PL9p-cold2; O=logs/shape-snap-PL5-plcold
names() { sed 's|^\./||; s|/build-[0-9a-f]*.*||; s|/[^/]*$||' "$@" | sort -u; }
mid9=$(comm -13 <(sort $N/cache-ready.txt) <(sort $N/cache-c4.txt) | names | grep -v triton | tr '\n' ' ' | cut -c1-300)
mid5=$(comm -13 <(sort $O/cache-ready.txt) <(sort $O/cache-c4.txt) | names | grep -v triton | tr '\n' ' ' | cut -c1-300)
st "pl34-2 PL9p cold cache, judge shape (lending + pull, two parts, eager loading, 52,000-token pool): $(grep -c 'failed=0' logs/shape-PL9p-cold2.out) of 2 rungs clean; OOM $(grep -c OutOfMemory $N/server.log); built while serving, not Triton: [$mid9] (PL5: [$mid5]); Triton directories built while serving: $(comm -13 <(sort $N/cache-ready.txt) <(sort $N/cache-c4.txt) | grep triton | names | grep -c .) (PL5 $(comm -13 <(sort $O/cache-ready.txt) <(sort $O/cache-c4.txt) | grep triton | names | grep -c .)); $(grep 'new cache files' logs/shape-PL9p-cold2.out | cut -c1-110 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl34 done"
