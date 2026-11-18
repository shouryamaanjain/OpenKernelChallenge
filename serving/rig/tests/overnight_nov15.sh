#!/usr/bin/env bash
# Overnight validation of the Nov 17 candidates (Nov 15 evening, after the host-cache A/B):
#   snap-V4 = patch-S2 + lending v2 + pull behind the gather + SP communicator warm-up   (patch-V4)
#   snap-W2 = patch-U + the same lending + warm-up + size diet a / c / c3 / c4            (patch-W2)
# Every step runs whatever the one before did. Output: logs/overnight-nov15.out.
cd /home/ubuntu/okc-work/serving/rig
S=/work/serving; D=/work/serving/rig/hid
LEND="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
real16k() {  # real16k NAME TAG FLAGS EXTRA_ENV: 16,384-row real-like chunks against snap-R1's dumps of real16k_check.sh
  RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto MAX_TOTAL_TOKENS=60000 CHUNK=16384 PGM=2048 TOL=1e9 TAG=$2 REUSE_A=-r16 \
    EXTRA_ENV_MORE="$4" FLAGS_MORE_B="$3" \
    tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-$1 12000,17000,20000 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
  grep -h "rig: expert lending\|rig: replicated o_proj" logs/sppair-tp4-e128-real$2/server-b.log | tail -3 | cut -c1-200
}
echo "##### communicator warm-up: V3 (none) vs V4 $(date -u +%T)"
tests/warmup_check.sh V3 V4
echo "##### V4: lending chain $(date -u +%T)"
tests/lending_chain10.sh V4
echo "##### V4: scales check $(date -u +%T)"
tests/lending_scales_check.sh V4
echo "##### V4: 16K real-like, forced lending $(date -u +%T)"
real16k V4 -v416 "--layernorm-sp-lend-experts" "$LEND"
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-r16-b $D/sppair-tp4-e128-real-v416-b --min-rows 8192
echo "##### W2: replicated o_proj chain (dummy pairs, both-flags soak, standard validation) $(date -u +%T)"
tests/oproj_chain8.sh W2
echo "##### W2: rank-order control on real-like weights $(date -u +%T)"
tests/oproj_real_check.sh W2
echo "##### W2: lending pairs with the lending flag only $(date -u +%T)"
N=W2; L=1300,9000,20000,6000
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$LEND" TAG=-q$N PGM=2048 FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-q$N-a $D/sppair-tp4-e128-real-q$N-b --min-rows 5120
echo "--- W2 flags off against snap-R1"
docker exec okc-serve python3 /work/serving/rig/tests/hidden_diff.py $D/sppair-tp4-e128-real-lnR1-b $D/sppair-tp4-e128-real-q$N-a --shards 4 --tol 1e-12 | tail -1
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$LEND RIG_LEND_BREAK=1" TAG=-qc$N PGM=2048 REUSE_A=-q$N FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-q$N-a $D/sppair-tp4-e128-real-qc$N-b --min-rows 5120 --expect wrong
echo "##### W2: scales check $(date -u +%T)"
tests/lending_scales_check.sh W2
echo "##### W2: 16K real-like, both flags $(date -u +%T)"
real16k W2 -w216 "--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj" "$LEND RIG_LOG_OPROJ=1"
docker exec okc-serve python3 /work/serving/rig/tests/first_layer_stats.py $D/sppair-tp4-e128-real-r16-b $D/sppair-tp4-e128-real-w216-b --min-rows 8192 --max-off 0.10
echo "##### W2: lending-on soak (lending flag only) $(date -u +%T)"
CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=400000 TAG=-lendW2 EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" \
  FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024 --layernorm-sp-lend-experts" \
  tests/run_verify_attn.sh 4 $S/snap-W2 -e128h64 16 3 20000 > logs/soak-lendW2.out 2>&1
grep -h "requests ok" logs/vattn-tp4-e128h64-lendW2/load.out | cut -c1-60; grep -h "tracebacks\|launch failed" logs/soak-lendW2.out
echo "OVERNIGHT done $(date -u +%T)"
