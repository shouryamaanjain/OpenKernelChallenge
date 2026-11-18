#!/usr/bin/env bash
# Rig tests of per-pass expert lending (wt-f), one after the other; waits for the validation chain of snap-R1:
#   1. torch's all_to_all_single with per-rank split sizes, 4 ranks on the one GPU
#   2. 4-rank SP pairs snap-N1 against wt-f with --layernorm-sp-lend-experts, lending forced on the dummy model's
#      balanced routing (shim: every loan counts, no charge for the borrowed call), hidden dumps at tolerance:
#      8,192-row chunks eager (reusing the p2e reference) and 16,384-row chunks eager (reusing p2x)
#   3. the same tree without the flag must stay bit-identical to snap-N1 (8,192-row chunks)
cd /home/ubuntu/okc-work/serving/rig
until grep -q "EPLB-SOAK R1 done" logs/validate-chain-R1.out 2>/dev/null; do sleep 10; done
S=/work/serving
L8=300,1300,6000,9000,4x800,20000
L16=17000,20000
echo "=== a2a probe $(date -u +%T)"
docker exec -e NCCL_MULTI_RANK_GPU_ENABLE=1 okc-serve bash -c "cd /tmp && timeout 600 python /work/serving/rig/tests/a2a_split_probe.py --ranks 4" 2>&1 | grep -v "^\[W\|Warning\|return func" | tail -6 | cut -c1-330
SHIM="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
echo "=== e1e: N1 vs wt-f lending, PGM 2048 $(date -u +%T)"
EXTRA_ENV_MORE="$SHIM" TAG=-e1e PGM=2048 REUSE_A=-p2e FLAGS_MORE="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-f $L8 48 2>&1 | grep -v "^n=\|^batch " | tail -30 | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128h64-e1e/server-b.log | tail -4 | cut -c1-200
echo "=== e1x: N1 vs wt-f lending, chunk 16384 $(date -u +%T)"
EXTRA_ENV_MORE="$SHIM" TAG=-e1x CHUNK=16384 PGM=2048 REUSE_A=-p2x FLAGS_MORE="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-f $L16 24 2>&1 | grep -v "^n=\|^batch " | tail -16 | cut -c1-200
grep -h "rig: expert lending" logs/sppair-tp4-e128h64-e1x/server-b.log | tail -4 | cut -c1-200
echo "=== e1n: N1 vs wt-f without the flag, PGM 2048 $(date -u +%T)"
EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1" TAG=-e1n PGM=2048 REUSE_A=-p2e \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-N1 $S/wt-f $L8 48 2>&1 | grep -v "^n=\|^batch \|rel L2 0.00e+00  worst row 0.00e+00" | tail -10 | cut -c1-200
echo "LENDING CHAIN 2 done $(date -u +%T)"
