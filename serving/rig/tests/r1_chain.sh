#!/usr/bin/env bash
# GPU queue after q1_chain.sh (rig-only), one after the other; waits for "Q1 CHAIN done" in logs/q1-chain.out:
#   1. F1 (bit-identical JIT RMSNorm, research/b41/f1): bit-exactness test with the module check, and timing
#   2. later-turn anatomy at 5 layers on wt-c (patch-Q + F1 + the API contract fast path): API-side stamps
#   3. 4-rank SP pair snap-N1 against wt-c, big forwards eager (must stay bit-identical with F1 in the path)
#   4. TP1 tree pair wt-next against wt-c (decode path with F1)
#   5. replicated o_proj (wt-d, --layernorm-sp-replicate-o-proj): 4-rank SP pairs against snap-N1 at 8,192- and
#      16,384-row chunks, hidden dumps at tolerance (one GEMM instead of rounded partials: not bit-identical)
cd /home/ubuntu/okc-work/serving/rig
until grep -q "Q1 CHAIN done" logs/q1-chain.out; do sleep 10; done
S=/work/serving
F1=/work/serving/research/b41/f1
L8=300,1300,6000,9000,4x800,20000
L16=17000,20000
echo "=== F1 bit-exact $(date -u +%T)"
docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$S/wt-c/python timeout 900 python $F1/test_f1_bitexact.py --real $S/rig/models/muse-L5-rank32-real --module" > logs/f1-bitexact.out 2>&1
echo "exit $?"; grep -v "Warning\|warn" logs/f1-bitexact.out | tail -25 | cut -c1-220
echo "=== F1 timing $(date -u +%T)"
docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$S/wt-c/python timeout 900 python $F1/time_f1.py" > logs/f1-time.out 2>&1
echo "exit $?"; grep -v "Warning\|warn" logs/f1-time.out | tail -30 | cut -c1-220
echo "=== anatomy L5 on wt-c $(date -u +%T)"
tests/run_later_turn_anatomy.sh 5 $S/wt-c 74160 5 2>&1 | grep "later-turn TTFT\|turn 4\|stamps\|tracebacks" | tail -6 | cut -c1-420
cp logs/anatomy-L5.out logs/anatomy-L5-wtc.out
echo "=== r1e: N1 vs wt-c, PGM 2048 $(date -u +%T)"
EXTRA_ENV_MORE=RIG_LOG_SP_PIPELINE=1 TAG=-r1e PGM=2048 REUSE_A=-p2e tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-c $L8 48 2>&1 \
  | grep -v "^n=\|^batch \|rel L2 0.00e+00  worst row 0.00e+00" | tail -12 | cut -c1-200
echo "=== r1 TP1 tree pair: wt-next vs wt-c $(date -u +%T)"
TAG=-r1 tests/run_tree_pair.sh 1 -rank32 $S/wt-next $S/wt-c 300,1300,6000,4x800,20000 96 2>&1 | grep -v "^n=\|^batch " | tail -14 | cut -c1-200
echo "=== d1e: N1 vs wt-d + replicated o_proj, PGM 2048 $(date -u +%T)"
EXTRA_ENV_MORE=RIG_LOG_SP_PIPELINE=1 TAG=-d1e PGM=2048 REUSE_A=-p2e FLAGS_MORE="--layernorm-sp-replicate-o-proj" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-d $L8 48 2>&1 | grep -v "^n=\|^batch " | tail -30 | cut -c1-200
echo "=== d1x: N1 vs wt-d + replicated o_proj, chunk 16384 $(date -u +%T)"
EXTRA_ENV_MORE=RIG_LOG_SP_PIPELINE=1 TAG=-d1x CHUNK=16384 PGM=2048 REUSE_A=-p2x FLAGS_MORE="--layernorm-sp-replicate-o-proj" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-d $L16 24 2>&1 | grep -v "^n=\|^batch " | tail -16 | cut -c1-200
echo "R1 CHAIN done $(date -u +%T)"
