#!/usr/bin/env bash
# Nov 15 evening queue: (1) lending with distinct, SiLU-range scales on S2 (tonight's check 2) with the wrong-scale
# control; (2) lending v2 (snap-V3) at 16K real-like chunks against R1's dumps; (3) its full chain; (4) its scales check.
cd /home/ubuntu/okc-work/serving/rig
S=/work/serving; D=/work/serving/rig/hid
tests/lending_scales_check.sh S2
echo "=== V3 + forced lending (v2) at 16K vs R1 $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto MAX_TOTAL_TOKENS=60000 CHUNK=16384 PGM=2048 TOL=1e9 TAG=-v316 REUSE_A=-r16 \
  EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-V3 12000,17000,20000 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128-real-v316/server-b.log | tail -2 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-r16-b $D/sppair-tp4-e128-real-v316-b --min-rows 8192
tests/lending_chain10.sh V3
tests/lending_scales_check.sh V3
echo "CHAIN 14 done $(date -u +%T)"
