#!/usr/bin/env bash
# Replicated o_proj on real-like weights (-e128-real, real loader: the ranks' weight shards differ, unlike the dummy
# model, whose shards are seeded identically on every rank and hide a wrong rank order). 4 ranks, 8,192-row chunks:
#   a  the snapshot without the flag
#   b  with --layernorm-sp-replicate-o-proj: after layer 0 nearly all rows differ by rounding only; a few percent
#      flip a routing tie (as the block-cyclic layout does against patch-N)
#   c  the owner lines the ranks' head outputs up in the wrong order (shim RIG_OPROJ_BREAK): nearly all rows far off
#   oproj_real_check.sh [NAME]
cd /home/ubuntu/okc-work/serving/rig
N=${1:-U1}; S=/work/serving; L=1300,9000,20000; D=/work/serving/rig/hid
OPROJ="--layernorm-sp-replicate-o-proj"
echo "=== real a/b: snap-$N without and with $OPROJ $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_OPROJ=1" TAG=-p$N PGM=2048 FLAGS_MORE_B="$OPROJ" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
grep -h "rig: replicated o_proj" logs/sppair-tp4-e128-real-p$N/server-b.log | tail -1 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/first_layer_stats.py $D/sppair-tp4-e128-real-p$N-a $D/sppair-tp4-e128-real-p$N-b --max-off 0.10
echo "=== real c: NEGATIVE CONTROL (wrong rank order) $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="RIG_OPROJ_BREAK=1" TAG=-pc$N PGM=2048 REUSE_A=-p$N FLAGS_MORE_B="$OPROJ" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/first_layer_stats.py $D/sppair-tp4-e128-real-p$N-a $D/sppair-tp4-e128-real-pc$N-b --min-off 0.90
echo "OPROJ REAL CHECK $N done $(date -u +%T)"
