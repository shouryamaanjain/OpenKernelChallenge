#!/usr/bin/env bash
# Pair tests of the two pipelined-collectives trees against snap-N1 at 4 ranks (rig-only), one after the other:
#   wt-b (rank-major sub-blocks, must be bit-identical) and wt-c (block-cyclic layout, same numerics class), each with
#   big prefill forwards eager (PGM 2048, the judge's flags) and graph-replayed (PGM 8192), and with 16,384-row chunks.
cd /home/ubuntu/okc-work/serving/rig
S=/work/serving
L8=300,1300,6000,9000,4x800,20000
L16=17000,20000
export EXTRA_ENV_MORE=RIG_LOG_SP_PIPELINE=1
run() { echo "=== $1 $(date -u +%T)"; shift; "$@" 2>&1 | grep -v "^n=\|^batch " | tail -${TAILN:-30} | cut -c1-200; }
# 8,192-row chunks, big forwards eager
run "p2e: N1 vs wt-b, PGM 2048" env TAG=-p2e PGM=2048 tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-b $L8 48
run "c1e: N1 vs wt-c, PGM 2048" env TAG=-c1e PGM=2048 REUSE_A=-p2e tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-c $L8 48
# 8,192-row chunks, graph-replayed (tree A recorded by the p1 run)
run "p2g: N1 vs wt-b, PGM 8192" env TAG=-p2g PGM=8192 REUSE_A=-p1 tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-b $L8 48
run "c1g: N1 vs wt-c, PGM 8192" env TAG=-c1g PGM=8192 REUSE_A=-p1 tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-c $L8 48
# 16,384-row chunks (4 sub-blocks), eager
run "p2x: N1 vs wt-b, chunk 16384" env TAG=-p2x CHUNK=16384 PGM=2048 tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-b $L16 24
run "c1x: N1 vs wt-c, chunk 16384" env TAG=-c1x CHUNK=16384 PGM=2048 REUSE_A=-p2x tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-c $L16 24
echo "CHAIN done $(date -u +%T)"
