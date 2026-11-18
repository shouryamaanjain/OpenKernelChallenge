#!/usr/bin/env bash
# Lending with per-expert global scales that a wrong lookup cannot hide (model -e128-reals = -e128-real with the
# gate_up weight_scale_2 set to +1 or -1 by (e + e // 32) % 2; in -e128-real every expert has the same scales, and
# a wrong POSITIVE scale cancels in the post-expert norm). 4 ranks, 8,192-row chunks eager, forced lending:
#   a  the snapshot without the flag
#   b  with --layernorm-sp-lend-experts: only lent rows change, by rounding (tests/lending_slice_check.py)
#   c  the borrowed expert runs with another expert's scale (shim RIG_LEND_BREAK_SCALE): must be far off
#   lending_scales_check.sh [NAME]
cd /home/ubuntu/okc-work/serving/rig
N=${1:-S2}; S=/work/serving; L=1300,9000; D=/work/serving/rig/hid
SHIM="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
echo "=== scales a/b: snap-$N without and with lending $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM" TAG=-g$N PGM=2048 FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-reals $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128-reals-g$N/server-b.log | tail -2 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-reals-g$N-a $D/sppair-tp4-e128-reals-g$N-b --min-rows 5120
echo "=== scales c: NEGATIVE CONTROL (another expert's scale) $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM RIG_LEND_BREAK_SCALE=1" TAG=-gc$N PGM=2048 REUSE_A=-g$N FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-reals $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-reals-g$N-a $D/sppair-tp4-e128-reals-gc$N-b --min-rows 5120 --expect wrong
echo "LENDING SCALES CHECK $N done $(date -u +%T)"
