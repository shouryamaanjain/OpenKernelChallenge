#!/usr/bin/env bash
# Queue 96b (Nov 18, builder b104, PL9q12a / PL9q12 pair; was queue_pl98, renamed: b98 uses pl98; run inside rig/gpu_slot.sh): KV + draft-pool pair REF (PL9q11) against
# snap-PL9q12 at TP4, 6 layers, real-like NVFP4 weights (-e128-real), lending + pull, two 4,096-row parts, same drafter
# (RIG_SEED_DRAFT=1), as pl94 but with 128 new tokens a prompt so that decode runs long: prompts of 12,300 / 9,000 /
# 300 tokens alone (1 request) and one batch of 4 x 3,000 (4 concurrent requests). Expected: target KV identical,
# draft pool identical, answers identical, drafts equal at every verify step (F1 acts in decode / verify; piece C
# removes the per-step accept broadcast and the per-prefill target broadcast).
# Then a cross-rank check of PL9q12 alone: SGLANG_ENABLE_RANK_CONSENSUS_CHECKER=1 (the scheduler's radix-cache and
# SWA-allocator decisions hashed across the 4 ranks; a divergence kills the server), 1 and 4 concurrent requests
# with 128 new tokens; if it fails, the same run on REF as the control.
#   queue_pl96.sh REF_TREE [B_TREE]
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
REF=${1:?reference tree}; B=${2:-/work/serving/snap-PL9q12}
W=/work/serving/rig
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
PFLAGS="--layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull"
PENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_SEED_DRAFT=1"
TAG=-$(basename $B) FLAGS="$PFLAGS" EXTRA_ENV_BOTH="$PENV" \
  tests/run_kv_pair.sh 4 6 -e128-real $REF $B 12300,9000,4x3000,300 128 > logs/kvpair-$(basename $B).out 2>&1
N=kvpair-tp4-L6-e128-real-$(basename $B); P=logs/kvpair-$(basename $B)
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 $W/tests/cmp_kv_numeric.py $W/kv/$N-a-p1 $W/kv/$N-b-p1 > $P.numeric.out 2>&1
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/research/b104/draft_steps.py $W/kv/$N-a-drafts $W/kv/$N-b-drafts > $P.steps.out 2>&1
st "pl96 [b104 pair] pair $REF against $B, 6 layers, real-like weights, TP4, lending + pull, same drafter, 128 new tokens: $(grep -E 'launch . failed|KV PAIR|^PASS|^FAIL|greedy prefix|WINDOW SCENARIO' $P.out | tr '\n' ';' | cut -c1-700) | $(grep -E 'float8|bfloat16' $P.out | cut -c1-210 | tr '\n' ';') | drafts: $(grep -A2 'drafter proposals' $P.out | tail -2 | tr '\n' ';' | cut -c1-200) | $(tr '\n' ';' < $P.steps.out | cut -c1-300) | numeric: differing draft writes $(grep -c '^B write' $P.numeric.out) | tracebacks a/b $(grep -c Traceback logs/$N/server-a.log 2>/dev/null)/$(grep -c Traceback logs/$N/server-b.log 2>/dev/null)"
docker exec okc-serve rm -rf $W/kv/$N-a $W/kv/$N-b $W/kv/$N-a-p1 $W/kv/$N-b-p1

consensus() {  # tree tag
  local tree=$1 tag=$2 L=logs/consensus-$(basename $1)
  mkdir -p $L
  ./ctl.sh stop > /dev/null 2>&1
  MODEL_SUFFIX=-e128-real LOAD_FORMAT=auto RIG_SHARE_EXPERTS=0 CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=640 MAX_TOTAL_TOKENS=40000 LOG=$W/logs/consensus-$(basename $tree)/server.log \
    EXTRA_ENV="SGLANG_ENABLE_RANK_CONSENSUS_CHECKER=1 $PENV" \
    nohup ./launch.sh 4 6 $tree --enable-layernorm-sp --layernorm-sp-min-tokens 1024 --max-prefill-tokens 8192 $PFLAGS > /dev/null 2>&1 &
  sleep 40
  if ! ./ctl.sh wait 30000 1500 > /dev/null 2>&1; then echo "launch failed" > $L/rec.out; return; fi
  timeout 1500 docker exec okc-serve python3 $W/tests/sp_compare.py record $W/logs/consensus-$(basename $tree)/rec.json --lengths 3000,4x3000,9000,4x2000 --new 128 > $L/rec.out 2>&1
  echo "exit $?" >> $L/rec.out
  sleep 5
  ./ctl.sh stop > /dev/null 2>&1
  echo "$tag: checker on $(grep -ac 'Rank consensus checker is enabled' $L/server.log) ranks; divergence lines $(grep -ac 'Found rank divergence' $L/server.log); tracebacks $(grep -ac Traceback $L/server.log); record $(tail -1 $L/rec.out); $(grep -ac 'Decode batch' $L/server.log) decode log lines, running-req max $(grep -ao '#running-req: [0-9]*' $L/server.log | awk '{print $2}' | sort -n | tail -1)"
}
R1=$(consensus $B b)
R2=""
if ! grep -q "divergence lines 0; tracebacks 0; record exit 0" <<< "$R1"; then R2=" | control on REF: $(consensus $REF a)"; fi
st "pl96 [b104 pair] cross-rank consensus check (SGLANG_ENABLE_RANK_CONSENSUS_CHECKER=1, TP4, prompts 3,000 / 4 x 3,000 / 9,000 / 4 x 2,000, 128 new tokens): $R1$R2"
./ctl.sh stop > /dev/null 2>&1
st "pl96 [b104] done"
