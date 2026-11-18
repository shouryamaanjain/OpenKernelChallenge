#!/usr/bin/env bash
# The expert path, lending and the replicated o_proj at 16,384-row chunks on real-like weights (intel batch 53:
# 16K had only run on the dummy model, whose experts output zeros). 4 ranks, prompts of 12,000 (one pass, 2 parts),
# 17,000 and 20,000 tokens (16,384-row passes, 4 parts), 60K-token KV pool.
#   1  snap-N1 (contiguous layout) vs snap-R1 (block-cyclic, pipelined): rounding plus a few percent of tie flips
#   2  snap-S2 with forced lending vs R1's dumps (S2 with the flag off equals R1): only lent rows change
#   3  snap-U1 with lending and the replicated o_proj vs R1's dumps: rounding plus tie flips
#   4  snap-V2 (lending v2) with forced lending vs R1's dumps
cd /home/ubuntu/okc-work/serving/rig
S=/work/serving; D=/work/serving/rig/hid; L=12000,17000,20000
export RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto MAX_TOTAL_TOKENS=60000 CHUNK=16384 PGM=2048 TOL=1e9
LEND="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
echo "=== 1. N1 vs R1 at 16K $(date -u +%T)"
TAG=-r16 EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1" tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-R1 $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/first_layer_stats.py $D/sppair-tp4-e128-real-r16-a $D/sppair-tp4-e128-real-r16-b --min-rows 8192 --max-off 0.10
echo "=== 2. S2 + forced lending at 16K vs R1 $(date -u +%T)"
TAG=-l16 REUSE_A=-r16 EXTRA_ENV_MORE="$LEND" FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-S2 $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128-real-l16/server-b.log | tail -2 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-r16-b $D/sppair-tp4-e128-real-l16-b --min-rows 8192
echo "=== 3. U1 + lending + replicated o_proj at 16K vs R1 $(date -u +%T)"
TAG=-u16 REUSE_A=-r16 EXTRA_ENV_MORE="$LEND RIG_LOG_OPROJ=1" FLAGS_MORE_B="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-U1 $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/first_layer_stats.py $D/sppair-tp4-e128-real-r16-b $D/sppair-tp4-e128-real-u16-b --min-rows 8192 --max-off 0.10
echo "=== 4. V2 + forced lending (v2) at 16K vs R1 $(date -u +%T)"
TAG=-v16 REUSE_A=-r16 EXTRA_ENV_MORE="$LEND" FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-V2 $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128-real-v16/server-b.log | tail -2 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-r16-b $D/sppair-tp4-e128-real-v16-b --min-rows 8192
echo "REAL 16K CHECK done $(date -u +%T)"
