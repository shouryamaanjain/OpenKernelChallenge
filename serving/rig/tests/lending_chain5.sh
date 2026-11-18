#!/usr/bin/env bash
# Lending stack snap-S1, continued: (1) the pair on real-like expert weights with its negative control
# (tests/lending_real_pair.sh); (2) the 16,384-row forced-lending pair on the dummy model with a smaller KV pool
# (4 ranks share the one GPU: the default pool leaves ~1 GB free, and the aux gather of a 16K-row pass needs 1.3 GB
# on top of the 4 lending scratches); (3) tests/s1_chain.sh (standard validation, lending-on soak).
cd /home/ubuntu/okc-work/serving/rig
N=${1:-S1}; S=/work/serving
tests/lending_real_pair.sh $N
# The same real-like model without lending: patch-R's tree and this tree with the flag off must match the reference
# bit for bit (their server pairs so far ran on the dummy model, whose experts output zeros).
for T in R1 $N; do
  echo "=== real: N1 vs snap-$T, no lending $(date -u +%T)"
  RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1" TAG=-ln$T PGM=2048 REUSE_A=-lr$N \
    tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-$T 1300,9000,20000 24 2>&1 | grep -v "^n=\|^batch \|rel L2 0.00e+00  worst row 0.00e+00" | tail -8 | cut -c1-200
done
echo "=== e1x: N1 vs snap-$N lending, chunk 16384, 120K-token KV pool $(date -u +%T)"
MAX_TOTAL_TOKENS=120000 EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" TAG=-x$N CHUNK=16384 PGM=2048 \
  REUSE_A=-p2x FLAGS_MORE="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/snap-$N 17000,20000 24 2>&1 | grep -v "^n=\|^batch \|rel L2 0.00e+00  worst row 0.00e+00" | tail -12 | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128h64-x$N/server-b.log | tail -4 | cut -c1-200
echo "LENDING CHAIN 5 pairs done $(date -u +%T)"
tests/s1_chain.sh $N
