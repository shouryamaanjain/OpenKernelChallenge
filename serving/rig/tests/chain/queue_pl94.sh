#!/usr/bin/env bash
# Queue 94 (PL9q11 step 3a; run inside rig/gpu_slot.sh): pl69 again with the PL9q11 tree as B: KV + draft-pool pair
# snap-PL9q9 against snap-PL9q11a at TP4, 6 layers, real-like NVFP4 weights (-e128-real, no BF16 layer: change 2 cannot
# run here, 6b and lending + pull on real values can), two 4,096-row parts, same drafter (RIG_SEED_DRAFT=1).
# Expected as pl69: target KV identical, draft pool bit-identical, answers identical, drafts equal.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
TAG=-q11r FLAGS="--layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull" \
  EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_SEED_DRAFT=1" \
  tests/run_kv_pair.sh 4 6 -e128-real /work/serving/snap-PL9q9 /work/serving/snap-PL9q11a > logs/kvpair-q11r.out 2>&1
N=kvpair-tp4-L6-e128-real-q11r
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/rig/tests/cmp_kv_numeric.py /work/serving/rig/kv/$N-a-p1 /work/serving/rig/kv/$N-b-p1 > logs/kvpair-q11r.numeric.out 2>&1
st "pl94 (pl69 with B = snap-PL9q11a) snap-PL9q9 against snap-PL9q11a, 6 layers, real-like NVFP4 weights, TP4, lending + pull, same drafter: $(grep -E 'launch . failed|KV PAIR|^PASS|^FAIL|greedy prefix|WINDOW SCENARIO' logs/kvpair-q11r.out | tr '\n' ';' | cut -c1-700) | $(grep -E 'float8|bfloat16' logs/kvpair-q11r.out | cut -c1-210 | tr '\n' ';') | drafts: $(grep -A2 'drafter proposals' logs/kvpair-q11r.out | tail -2 | tr '\n' ';' | cut -c1-200) | numeric: differing draft writes $(grep -c '^B write' logs/kvpair-q11r.numeric.out) | tracebacks a/b $(grep -c Traceback logs/$N/server-a.log 2>/dev/null)/$(grep -c Traceback logs/$N/server-b.log 2>/dev/null)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl94 done"
