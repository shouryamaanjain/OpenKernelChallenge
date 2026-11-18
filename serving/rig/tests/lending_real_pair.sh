#!/usr/bin/env bash
# Lending on real-like expert weights (model -e128-real through the real loader: random NVFP4 codes, finite scales),
# where the experts' outputs matter (the plain dummy model's block scales are zero, so its experts output zeros and
# its pairs are blind to the borrowed path). 4 ranks, 8,192-row chunks eager, forced lending:
#   a   snap-N1, no lending (reference)
#   b   SNAP with --layernorm-sp-lend-experts: the first aux slice that differs must differ by rounding only
#   c   the same with the borrower pulling the WRONG expert (shim RIG_LEND_BREAK): must be far off
#   lending_real_pair.sh [SNAP]
cd /home/ubuntu/okc-work/serving/rig
N=${1:-S1}; S=/work/serving; L=1300,9000,20000
SHIM="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
echo "=== real a/b: N1 vs snap-$N lending $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM" TAG=-lr$N PGM=2048 FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-$N $L 24 2>&1 | grep -v "^n=\|^batch " | tail -14 | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128-real-lr$N/server-b.log | tail -4 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/aux_slices_diff.py /work/serving/rig/hid/sppair-tp4-e128-real-lr$N-a /work/serving/rig/hid/sppair-tp4-e128-real-lr$N-b
echo "=== real c: NEGATIVE CONTROL (wrong expert pulled) $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM RIG_LEND_BREAK=1" TAG=-lc$N PGM=2048 REUSE_A=-lr$N FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-$N $L 24 2>&1 | grep -v "^n=\|^batch " | tail -8 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/aux_slices_diff.py /work/serving/rig/hid/sppair-tp4-e128-real-lr$N-a /work/serving/rig/hid/sppair-tp4-e128-real-lc$N-b
echo "LENDING REAL PAIR $N done $(date -u +%T)"
