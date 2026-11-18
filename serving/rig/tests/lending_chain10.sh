#!/usr/bin/env bash
# Validation of a lending-stack snapshot (default S2), one step after the other:
#   1. real-like expert weights (-e128-real, real loader), 4 ranks, 8,192-row chunks eager, forced lending (shim):
#        a  the snapshot without the flag (reference; also compared with snap-R1's dumps of the same prompts: the
#           tree with the flag off must equal patch-R's tree bit for bit)
#        b  with --layernorm-sp-lend-experts: tests/lending_slice_check.py (only lent rows change, by rounding)
#        c  negative control, the borrower pulls the wrong expert (shim RIG_LEND_BREAK): must be far off
#   2. dummy model, 16,384-row chunks eager with forced lending and a 120K-token KV pool (4 ranks share the one GPU):
#      no crash, no hang, dumps equal to the reference (the dummy model's experts output zeros: plumbing only)
#   3. tests/s1_chain.sh (standard validation with the flag off, 4-rank multi-turn soak with the flag on)
#   lending_chain10.sh [NAME]   (lending v2 trees: a 6,000-token prompt is added, whose one pass lends at the 5,120-row floor)
cd /home/ubuntu/okc-work/serving/rig
N=${1:-V1}; S=/work/serving; L=1300,9000,20000,6000; D=/work/serving/rig/hid
SHIM="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
echo "=== real a/b: snap-$N without and with lending $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM" TAG=-q$N PGM=2048 FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128-real-q$N/server-b.log | tail -4 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-q$N-a $D/sppair-tp4-e128-real-q$N-b --min-rows 5120
echo "--- flag off against snap-R1 (hidden_diff, all layers)"
docker exec okc-serve python3 /work/serving/rig/tests/hidden_diff.py $D/sppair-tp4-e128-real-lnR1-b $D/sppair-tp4-e128-real-q$N-a --shards 4 --tol 1e-12 | grep -v "rel L2 0.00e+00  worst row 0.00e+00" | tail -4 | cut -c1-200
echo "=== real c: NEGATIVE CONTROL (wrong expert pulled) $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_MORE="$SHIM RIG_LEND_BREAK=1" TAG=-qc$N PGM=2048 REUSE_A=-q$N FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N $L 24 2>&1 | grep "tracebacks\|failed\|SPPAIR" | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-q$N-a $D/sppair-tp4-e128-real-qc$N-b --min-rows 5120 --expect wrong
echo "=== 16K: N1 vs snap-$N lending, chunk 16384, 120K-token KV pool $(date -u +%T)"
MAX_TOTAL_TOKENS=60000 EXTRA_ENV_MORE="$SHIM" TAG=-x$N CHUNK=16384 PGM=2048 REUSE_A=-p2x FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/snap-$N 17000,20000 24 2>&1 | grep -v "^n=\|^batch \|rel L2 0.00e+00  worst row 0.00e+00" | tail -12 | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128h64-x$N/server-b.log | tail -4 | cut -c1-200
echo "LENDING CHAIN 10 pairs done $(date -u +%T)"
tests/s1_chain.sh $N
