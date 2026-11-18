#!/usr/bin/env bash
# Validation of the replicated o_proj stack (default U1 = snap-S2 + --layernorm-sp-replicate-o-proj), one step after
# the other. The attention path carries real values on the dummy model (only its experts output zeros), so the
# dummy pairs see the exchange; a wrong rank order in it is the negative control.
#   1. dummy, 4 ranks, 8,192-row chunks eager: the tree without and with the flag; hidden dumps within rounding
#   2. the same with the owner lining the ranks' head outputs up in the wrong order (shim RIG_OPROJ_BREAK): must FAIL
#   3. dummy, 16,384-row chunks (4 parts), the flag plus forced lending, 60K-token KV pool: against patch-N's dumps
#   4. 4-rank multi-turn soak with both flags, prefill graphs to 2,048 rows as on the judge
#   5. the standard tree validation (validate_tree.sh: every flag off)
#   6. real-like weights, both flags, forced lending: no crash; first-layer statistics against the tree with no flag
#   oproj_chain8.sh [NAME]
cd /home/ubuntu/okc-work/serving/rig
N=${1:-U1}; S=/work/serving; D=/work/serving/rig/hid
L8=300,1300,6000,9000,4x800,20000
OPROJ="--layernorm-sp-replicate-o-proj"
echo "=== 1. dummy 8K: snap-$N without and with $OPROJ $(date -u +%T)"
EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1 RIG_LOG_OPROJ=1" TAG=-o$N PGM=2048 FLAGS_MORE_B="$OPROJ" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-$N $S/snap-$N $L8 48 2>&1 | grep -v "^n=\|^batch " | tail -26 | cut -c1-200
grep -h "rig: replicated o_proj" logs/sppair-tp4-e128h64-o$N/server-b.log | tail -2 | cut -c1-200
grep -h "avail mem" logs/sppair-tp4-e128h64-o$N/server-a.log | grep "Load weight end" | head -1 | cut -c1-200
grep -h "avail mem" logs/sppair-tp4-e128h64-o$N/server-b.log | grep "Load weight end" | head -1 | cut -c1-200
echo "=== 2. NEGATIVE CONTROL (wrong rank order), must FAIL $(date -u +%T)"
EXTRA_ENV_MORE="RIG_OPROJ_BREAK=1" TAG=-ob$N PGM=2048 REUSE_A=-o$N FLAGS_MORE_B="$OPROJ" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-$N $S/snap-$N $L8 48 2>&1 | grep -v "^n=\|^batch " | tail -8 | cut -c1-200
echo "=== 3. dummy 16K: N1 vs snap-$N with $OPROJ and forced lending $(date -u +%T)"
MAX_TOTAL_TOKENS=60000 EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1 RIG_LOG_OPROJ=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" TAG=-ox$N CHUNK=16384 \
  PGM=2048 REUSE_A=-p2x FLAGS_MORE_B="$OPROJ --layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/snap-$N 17000,20000 24 2>&1 | grep -v "^n=\|^batch " | tail -12 | cut -c1-200
grep -h "rig: expert lending\|rig: replicated o_proj" logs/sppair-tp4-e128h64-ox$N/server-b.log | tail -5 | cut -c1-200
echo "=== 4. soak with both flags $(date -u +%T)"
CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=400000 TAG=-both$N \
  EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1" \
  FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024 --layernorm-sp-lend-experts $OPROJ" \
  tests/run_verify_attn.sh 4 $S/snap-$N -e128h64 16 3 20000 > logs/soak-both$N.out 2>&1
grep -h "requests ok" logs/vattn-tp4-e128h64-both$N/load.out | cut -c1-60
grep -h "tracebacks\|launch failed" logs/soak-both$N.out
grep -h "rig: expert lending\|rig: replicated o_proj" logs/vattn-tp4-e128h64-both$N/server.log | tail -4 | cut -c1-200
echo "=== 5. standard validation $(date -u +%T)"
tests/validate_tree.sh $N
echo "=== 6. real-like weights, both flags $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1" TAG=-r$N PGM=2048 \
  FLAGS_MORE_B="$OPROJ --layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N 1300,9000,20000 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/hidden_diff.py $D/sppair-tp4-e128-real-qS2-a $D/sppair-tp4-e128-real-r$N-a --shards 4 --tol 1e-12 | tail -1
docker exec okc-serve python3 /work/serving/rig/tests/aux_slices_diff.py $D/sppair-tp4-e128-real-r$N-a $D/sppair-tp4-e128-real-r$N-b
echo "OPROJ CHAIN 8 $N done $(date -u +%T)"
