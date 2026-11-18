#!/usr/bin/env bash
# Rig tests of the frozen lending stack (snap-S1 = patch-S), then its validation chain:
#   e1e  4-rank SP pair snap-N1 against snap-S1 with --layernorm-sp-lend-experts, forced lending (shim), 8,192-row
#        chunks eager: hidden dumps must match the reference (the dummy model's routing gives bit-identical sums)
#   e1b  the same with the borrower pulling the WRONG expert (shim RIG_LEND_BREAK): must FAIL, or e1e proves nothing
#   e1x  16,384-row chunks eager, with a smaller KV pool: 4 ranks share the one GPU, and 4 lending scratches
#        (0.9 GB each) left the 1.3 GB aux gather of a 16K-row pass without room at the default fraction
#   then tests/s1_chain.sh S1 (standard validation with the flag off, and a multi-turn soak with the flag on)
cd /home/ubuntu/okc-work/serving/rig
S=/work/serving
L8=300,1300,6000,9000,4x800,20000
L16=17000,20000
SHIM="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
echo "=== e1e: N1 vs S1 lending, PGM 2048 $(date -u +%T)"
EXTRA_ENV_MORE="$SHIM" TAG=-s1e PGM=2048 REUSE_A=-p2e FLAGS_MORE="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/snap-S1 $L8 48 2>&1 | grep -v "^n=\|^batch \|rel L2 0.00e+00  worst row 0.00e+00" | tail -12 | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128h64-s1e/server-b.log | tail -4 | cut -c1-200
echo "=== e1b: NEGATIVE CONTROL (wrong expert pulled), must FAIL $(date -u +%T)"
EXTRA_ENV_MORE="$SHIM RIG_LEND_BREAK=1" TAG=-s1b PGM=2048 REUSE_A=-p2e FLAGS_MORE="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/snap-S1 $L8 48 2>&1 | grep -v "^n=\|^batch \|rel L2 0.00e+00  worst row 0.00e+00" | tail -14 | cut -c1-200
echo "=== e1x: N1 vs S1 lending, chunk 16384, MEM_FRAC 0.75 $(date -u +%T)"
MEM_FRAC=0.75 EXTRA_ENV_MORE="$SHIM" TAG=-s1x CHUNK=16384 PGM=2048 REUSE_A=-p2x FLAGS_MORE="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/snap-S1 $L16 24 2>&1 | grep -v "^n=\|^batch \|rel L2 0.00e+00  worst row 0.00e+00" | tail -12 | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128h64-s1x/server-b.log | tail -4 | cut -c1-200
echo "LENDING CHAIN 4 pairs done $(date -u +%T)"
tests/s1_chain.sh S1
