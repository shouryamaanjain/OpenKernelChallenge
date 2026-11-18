#!/usr/bin/env bash
# Validation of a lending-stack snapshot (default S1), one step after the other:
#   1. the standard tree validation (validate_tree.sh: TP1 pair, smoke, rebalancer pair, 4-rank soak, memcheck);
#      none of it passes --layernorm-sp-lend-experts, so it shows the tree is unchanged with the flag off
#   2. a 4-rank multi-turn soak WITH the flag, prefill graphs only up to 2,048 rows as on the judge, so the
#      8,192-row chunks of the 20,000-token first turns run eagerly and lend (shim: every loan counts)
#   s1_chain.sh [NAME]
cd /home/ubuntu/okc-work/serving/rig
N=${1:-S1}; T=/work/serving/snap-$N
tests/validate_tree.sh $N
echo "=== lending soak $(date -u +%T)"
CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=400000 TAG=-lend$N \
  EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1" \
  FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024 --layernorm-sp-lend-experts" \
  tests/run_verify_attn.sh 4 $T -e128h64 16 3 20000 > logs/soak-lend$N.out 2>&1
grep -h "requests ok" logs/vattn-tp4-e128h64-lend$N/load.out | cut -c1-60
grep -h "tracebacks\|launch failed" logs/soak-lend$N.out
grep -h "rig: expert lending" logs/vattn-tp4-e128h64-lend$N/server.log | tail -4 | cut -c1-200
echo "S1 CHAIN $N done $(date -u +%T)"
