#!/usr/bin/env bash
# Soak of a frozen tree with the rebalancer's stop-rule flags at 4 ranks (rig-only): sequence-parallel prefill with
# 8,192-row chunks run eagerly (the judge's flags), the slot threshold, the swap rebalancer every 8 passes, and the
# balancedness threshold at 0.72 (the rig's dummy routing is balanced: every check must skip) and at 0.999 (one
# rebalance must run). Functional results only.
#   soak_eplb_stop_rule.sh NAME      tree = serving/snap-NAME (one with the pipelined SP collectives: the shim log
#                                    switch needs them), outputs rig/logs/eplb-soak-NAME-th*.out
# Prints per threshold: requests, rebalances, skip lines, tracebacks, and whether the pipelined SP collectives ran.
cd /home/ubuntu/okc-work/serving/rig
N=$1; T=/work/serving/snap-$N
for th in 0.72 0.999; do
  tag=-$N-th$th
  FLAGS="--enable-layernorm-sp --layernorm-sp-min-tokens 1024 --min-free-slots-delay 12 --eplb-min-rebalancing-utilization-threshold $th --expert-balancedness-report-mode server_log" \
    CHUNK=8192 PGM=2048 TAG=$tag EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1" \
    tests/run_eplb_soak.sh 4 $T -e128-real 8 4 9000 > logs/eplb-soak$tag.out 2>&1
  log=logs/eplb-soak-tp4-e128-real$tag/server.log
  echo "== $N threshold $th: $(grep -h 'requests ok' logs/eplb-soak-tp4-e128-real$tag/load.out | cut -c1-40) | $(grep -h '^rebalances' logs/eplb-soak$tag.out) |" \
    "skip lines $(grep -c 'Skipped ep rebalancing' $log) | $(grep -h '^tracebacks' logs/eplb-soak$tag.out) | pipelined-path lines $(grep -c 'pipelined SP collective path active' $log)"
done
echo "EPLB-SOAK $N done $(date -u +%T)"
