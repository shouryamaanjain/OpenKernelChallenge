#!/usr/bin/env bash
# Queue 69 (pl68 again, the shim drawing 1,024 rows at a time: pl68 ran out of memory in its fp32 draw; pl67 again with the SAME drafter in both trees: RIG_SEED_DRAFT=1; pl67 compared two different dummy drafters): wt-pl9v = snap-PL9q9 + "6b": an SP pass's captured
# states are projected by the drafter's fc + norm on the rank that holds the rows, BEFORE their gather (16 KB a row
# gathered instead of 80); replicated rows keep the split fc through a column slice of the whole weight.
#   Pair against snap-PL9q9 at TP4 (6 layers, real-like weights, lending + pull, two 4,096-row parts): answers and
#   target KV must be identical; the draft pool may differ by single bf16 steps where the projection's batch shape
#   changed (numeric comparison, tests/cmp_kv_numeric.py).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
TAG=-v2 FLAGS="--layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull" \
  EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_SEED_DRAFT=1" \
  tests/run_kv_pair.sh 4 6 -e128-real /work/serving/snap-PL9q9 /work/serving/wt-pl9v > logs/kvpair-v2.out 2>&1
N=kvpair-tp4-L6-e128-real-v2
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/rig/tests/cmp_kv_numeric.py /work/serving/rig/kv/$N-a-p1 /work/serving/rig/kv/$N-b-p1 > logs/kvpair-v2.numeric.out 2>&1
st "pl69 (drafter redrawn by name in both trees) snap-PL9q9 against wt-pl9v (draft context projected per shard before the gather), 6 layers, real-like weights, TP4, lending + pull: $(grep -E 'launch . failed|KV PAIR|^PASS|^FAIL|greedy prefix' logs/kvpair-v2.out | tr '\n' ';' | cut -c1-330) | $(grep -E 'float8|bfloat16' logs/kvpair-v2.out | cut -c1-210 | tr '\n' ';') | numeric: differing draft writes $(grep -c '^B write' logs/kvpair-v2.numeric.out); worst $(grep '^B write' logs/kvpair-v2.numeric.out | sort -t'|' -k1 | grep -o 'max |dK| / max |K| [0-9.e+-]*' | awk '{print $NF}' | sort -g | tail -1) of max |K|; $(grep '^B write' logs/kvpair-v2.numeric.out | head -2 | cut -c1-230 | tr '\n' ';') | tracebacks b $(grep -c Traceback logs/$N/server-b.log 2>/dev/null)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl69 done"
