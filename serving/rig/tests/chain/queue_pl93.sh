#!/usr/bin/env bash
# THIRD TRY pl93s: pl93r ran tree A (PL9q9) out of the shared card at the 12,300-token prompt's 4,096-row part (stock
# fused BF16 scratch, four ranks at 19.2-20.2 GiB; tree B ran through): now model -e64b2 (16 experts a rank, half the BF16
# weights; lending cannot run there, so it is off and RIG_SORT_BF16=1 keeps the by-expert gating at the trees' own
# thresholds without the lending flag). Lending + 6b on real-like weights: pl94.
# Queue 93 (b98, PL9q11 step 3b, second try pl93r; run inside rig/gpu_slot.sh): KV + draft-pool pair snap-PL9q9 (A) against snap-PL9q11a (B =
# PL9q9 + 6b + BF16 experts by expert from 4,096 rows) at TP4, lending + pull, where change 2 actually runs:
#   model -e128b2 (BF16 experts in layers 0 and 4, 32 experts a rank: the rig model with both lending and BF16 layers;
#   -e64b-real is degenerate, pl47-2) with RIG_BF16_RANDOM=1 (the BF16 experts become N(0, 0.02), seeded per rank and
#   layer, at their first by-expert call) and RIG_SEED_DRAFT=1 (the same drafter in both trees, as pl69);
#   the trees' own thresholds (no RIG_SORT_BF16_MIN): 12,288-row passes, 8,192-row parts. The first prompt (9,000 rows,
#   one part) runs by expert in BOTH trees, so both draw the BF16 weights at the same call; then 12,300 (8,192 + 4,096),
#   6,000, 5,000, 7,000, 4,100 and the window prompt (6,000) give parts of 4,096-8,191 rows: by expert in B, fused in A.
#   RIG_LOG_SORTED=1 (rank 0, both trees): every by-expert call is logged with its rows (the proof that the path ran;
#   pl93's first try with RIG_BF16_SORT_CHECK ran the card full in its second, fused call). SHARE=1: layers of one expert class share their experts
#   (as launch.sh does at TP > 1), so four ranks fit the card at 12,288-row passes.
# Expected: target KV identical, draft pool bit-identical, answers identical, drafts equal.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
TAG=-q11s SHARE=1 LOAD_FORMAT=dummy CHUNK=12288 LONG=6000 \
  FLAGS="--layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  EXTRA_ENV_BOTH="RIG_SORT_BF16=1 RIG_SEED_DRAFT=1 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1" \
  /home/ubuntu/okc-work/serving/research/b98/run_kv_pair_q11.sh 4 5 -e64b2 /work/serving/snap-PL9q9 /work/serving/snap-PL9q11a \
  9000,12300,6000,5000,7000,4100,3x3000,300 > logs/kvpair-q11s.out 2>&1
N=kvpair-tp4-L5-e64b2-q11s
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/rig/tests/cmp_kv_numeric.py /work/serving/rig/kv/$N-a-p1 /work/serving/rig/kv/$N-b-p1 > logs/kvpair-q11s.numeric.out 2>&1
rows() { grep -ah 'rig: BF16 by expert: rows' logs/$N/server-$1.log | awk '{print $NF}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}'; }
st "pl93s snap-PL9q9 against snap-PL9q11a (6b + BF16 by expert from 4,096 rows), -e64b2 (16 experts a rank: no lending; by-expert path at the trees' own thresholds via RIG_SORT_BF16=1) with N(0, 0.02) BF16 experts, same drafter, TP4, pull, 12,288-row passes (8,192 + 4,096 parts): $(grep -E 'launch . failed|KV PAIR|^PASS|^FAIL|greedy prefix|WINDOW SCENARIO' logs/kvpair-q11s.out | tr '\n' ';' | cut -c1-700) | $(grep -E 'float8|bfloat16' logs/kvpair-q11s.out | cut -c1-210 | tr '\n' ';') | drafts: $(grep -A2 'drafter proposals' logs/kvpair-q11s.out | tail -2 | tr '\n' ';' | cut -c1-200) | numeric: differing draft writes $(grep -c '^B write' logs/kvpair-q11s.numeric.out) | by-expert calls (rank 0) A: $(rows a)| B: $(rows b)| tracebacks a/b $(grep -c Traceback logs/$N/server-a.log 2>/dev/null)/$(grep -c Traceback logs/$N/server-b.log 2>/dev/null)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl93 done"
