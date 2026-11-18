#!/usr/bin/env bash
# Validation of the lower-floor lending variant (default T1 = snap-S2 with the floor at 5,120 rows; the trees differ
# in that one constant, which is read only when the flag is on, so the flag-off validation of S2 covers it):
#   1. real-like weights, 4 ranks, forced lending, prompts of 6,000 and 9,000 tokens (a 6,000-row pass lends here
#      and not in S2): same-tree slice check, then the wrong-expert negative control
#   2. the 4-rank multi-turn soak with the flag on (prefill graphs to 2,048 rows, as on the judge)
#   lending_chain7.sh [NAME]
cd /home/ubuntu/okc-work/serving/rig
N=${1:-T1}; S=/work/serving; L=1300,6000,9000; D=/work/serving/rig/hid
SHIM="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
echo "=== real a/b: snap-$N without and with lending $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM" TAG=-q$N PGM=2048 FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128-real-q$N/server-b.log | tail -4 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-q$N-a $D/sppair-tp4-e128-real-q$N-b --min-rows 5120
echo "=== real c: NEGATIVE CONTROL (wrong expert pulled) $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM RIG_LEND_BREAK=1" TAG=-qc$N PGM=2048 REUSE_A=-q$N FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-q$N-a $D/sppair-tp4-e128-real-qc$N-b --min-rows 5120 --expect wrong
echo "=== lending soak $(date -u +%T)"
CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=400000 TAG=-lend$N \
  EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" \
  FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024 --layernorm-sp-lend-experts" \
  tests/run_verify_attn.sh 4 $S/snap-$N -e128h64 16 3 20000 > logs/soak-lend$N.out 2>&1
grep -h "requests ok" logs/vattn-tp4-e128h64-lend$N/load.out | cut -c1-60
grep -h "tracebacks\|launch failed" logs/soak-lend$N.out
grep -h "rig: expert lending" logs/vattn-tp4-e128h64-lend$N/server.log | tail -4 | cut -c1-200
echo "LENDING CHAIN 7 $N done $(date -u +%T)"
