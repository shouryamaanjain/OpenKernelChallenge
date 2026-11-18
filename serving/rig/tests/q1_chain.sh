#!/usr/bin/env bash
# GPU queue for Nov 15 (rig-only), one after the other:
#   1. later-turn anatomy at 1 user through /generate with ids, 5 and 20 layers (one rank-shaped rank)
#   2. server-level validation of snap-Q1 (block-cyclic pipelined SP collectives): validate_tree.sh
#   3. the rebalancer stop-rule soak on snap-Q1 (the combination a scored run may use)
#   4. the same soak on snap-P1 (the fallback variant)
cd /home/ubuntu/okc-work/serving/rig
echo "=== anatomy L5 $(date -u +%T)"
tests/run_later_turn_anatomy.sh 5 /work/serving/snap-Q1 2>&1 | tail -3
echo "=== anatomy L20 $(date -u +%T)"
tests/run_later_turn_anatomy.sh 20 /work/serving/snap-Q1 2>&1 | tail -3
echo "=== validate Q1 $(date -u +%T)"
tests/validate_tree.sh Q1 2>&1 | tail -16
echo "=== eplb soak Q1 $(date -u +%T)"
tests/soak_eplb_stop_rule.sh Q1 2>&1 | tail -4
echo "=== eplb soak P1 $(date -u +%T)"
tests/soak_eplb_stop_rule.sh P1 2>&1 | tail -4
echo "Q1 CHAIN done $(date -u +%T)"
