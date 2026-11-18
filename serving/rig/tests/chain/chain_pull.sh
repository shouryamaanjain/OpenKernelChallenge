#!/usr/bin/env bash
# Validation of the pulled qkv gather (--layernorm-sp-pull-gather N = copies in flight; default tree snap-CE5), one step after the other.
# The attention path carries real values on the dummy model (only its experts output zeros), so the dummy pairs see
# the pulled rows; reading the wrong peer's outbox is the negative control. Rig-only: all ranks share one GPU, so
# the copies are local (function and ordering are tested, not the link).
#   1. dummy, 4 ranks, 8,192-row chunks eager: the tree without and with the flag; hidden dumps within rounding
#   1b. the same with every peer's copy in flight
#   2. the same with every copy reading the WRONG peer's outbox (shim RIG_PULL_BREAK): must FAIL
#   3. dummy, 16,384-row chunks, the flag + forced lending + replicated o_proj + 2 replica rows, 60K-token KV pool,
#      against the tree with lending + o_proj + replica rows only
#   4. 4-rank multi-turn soak with every flag, prefill graphs to 2,048 rows as on the judge
#   5. real-like weights, every flag, forced lending: no crash; continuations against the tree without the pull flag
#   chain_pull.sh [NAME]
cd /home/ubuntu/okc-work/serving/rig
N=${1:-CE5}; S=/work/serving; D=/work/serving/rig/hid
L8=300,1300,6000,9000,4x800,20000
PULL="--layernorm-sp-pull-gather 1"
SUM=logs/chain-$N-pull.summary; : > $SUM
note() { echo ">>> $1" | tee -a $SUM; }
echo "=== 1. dummy 8K: snap-$N without and with $PULL $(date -u +%T)"
EXTRA_ENV_MORE="RIG_LOG_PULL=1" TAG=-pl$N PGM=2048 FLAGS_MORE_B="$PULL" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-$N $S/snap-$N $L8 48 > logs/chain-$N-pull.1.out 2>&1
grep -v "^n=\|^batch " logs/chain-$N-pull.1.out | tail -26 | cut -c1-200
note "1 pair: $(grep -v "^n=\|^batch " logs/chain-$N-pull.1.out | tail -4 | cut -c1-130 | tr '\n' ';')"
note "1 path: $(grep -h "rig: pulled qkv gathers" logs/sppair-tp4-e128h64-pl$N/server-b.log | tail -1 | sed 's/.*rig: //' | cut -c1-80)"
note "1 load: $(grep -h "SP g of" logs/sppair-tp4-e128h64-pl$N/server-b.log | tail -1 | sed 's/.*SP g of/SP g of/' | cut -c1-200)"
note "1 late repeat: $(grep -c "least of" logs/sppair-tp4-e128h64-pl$N/server-b.log) lines with minima (4 ranks x 5 at load + 5 from rank 0 at the first verify forward = 25); last one $(grep -n "least of" logs/sppair-tp4-e128h64-pl$N/server-b.log | tail -1 | cut -d: -f1) of $(wc -l < logs/sppair-tp4-e128h64-pl$N/server-b.log) log lines, ready line at $(grep -n "fired up\|startup complete" logs/sppair-tp4-e128h64-pl$N/server-b.log | head -1 | cut -d: -f1)"
echo "=== 1b. the same with every peer's copy in flight (3 at 4 ranks) $(date -u +%T)"
EXTRA_ENV_MORE="RIG_LOG_PULL=1" TAG=-pl3$N PGM=2048 REUSE_A=-pl$N FLAGS_MORE_B="--layernorm-sp-pull-gather 3" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-$N $S/snap-$N $L8 48 > logs/chain-$N-pull.1b.out 2>&1
note "1b pair, 3 in flight: $(grep -v "^n=\|^batch " logs/chain-$N-pull.1b.out | tail -4 | cut -c1-130 | tr '\n' ';')"
echo "=== 2. NEGATIVE CONTROL (wrong peer), must FAIL $(date -u +%T)"
EXTRA_ENV_MORE="RIG_PULL_BREAK=1" TAG=-plb$N PGM=2048 REUSE_A=-pl$N FLAGS_MORE_B="$PULL" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-$N $S/snap-$N $L8 48 > logs/chain-$N-pull.2.out 2>&1
note "2 control: $(grep -v "^n=\|^batch " logs/chain-$N-pull.2.out | tail -4 | cut -c1-130 | tr '\n' ';')"
echo "=== 3. dummy 16K: lending + o_proj + 2 replica rows, without and with $PULL $(date -u +%T)"
STACK="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --layernorm-sp-expert-replicas 2"
MAX_TOTAL_TOKENS=60000 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1" EXTRA_ENV_MORE="RIG_LOG_PULL=1" TAG=-plx$N \
  CHUNK=16384 PGM=640 FLAGS_MORE="$STACK" FLAGS_MORE_B="$PULL" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-$N $S/snap-$N 17000,20000 24 > logs/chain-$N-pull.3.out 2>&1
note "3 pair 16K: $(grep -v "^n=\|^batch " logs/chain-$N-pull.3.out | tail -4 | cut -c1-130 | tr '\n' ';')"
note "3 path: $(grep -h "rig: pulled qkv gathers\|rig: expert lending\|rig: replicated o_proj" logs/sppair-tp4-e128h64-plx$N/server-b.log | tail -3 | sed 's/.*rig: //' | cut -c1-70 | tr '\n' ';')"
note "3 load: $(grep -h "SP g of" logs/sppair-tp4-e128h64-plx$N/server-b.log | head -1 | sed 's/.*SP g of/SP g of/' | cut -c1-110)"
echo "=== 4. soak with every flag $(date -u +%T)"
CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=400000 TAG=-pull$N \
  EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1 RIG_LOG_PULL=1" \
  FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024 $STACK $PULL" \
  tests/run_verify_attn.sh 4 $S/snap-$N -e128h64 16 3 20000 > logs/soak-pull$N.out 2>&1
note "4 soak: $(grep -h "requests ok" logs/vattn-tp4-e128h64-pull$N/load.out | cut -c1-60); tracebacks $(grep -c "Traceback" logs/vattn-tp4-e128h64-pull$N/server.log); $(grep -h "rig: pulled qkv gathers" logs/vattn-tp4-e128h64-pull$N/server.log | tail -1 | sed 's/.*rig: //' | cut -c1-60)"
echo "=== 5. real-like weights, every flag $(date -u +%T)"
RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1" EXTRA_ENV_MORE="RIG_LOG_PULL=1" \
  TAG=-plr$N PGM=640 FLAGS_MORE="$STACK" FLAGS_MORE_B="$PULL" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-$N $S/snap-$N 1300,9000,20000 24 > logs/chain-$N-pull.5.out 2>&1
note "5 real: $(grep -v "^n=\|^batch " logs/chain-$N-pull.5.out | tail -5 | cut -c1-130 | tr '\n' ';')"
note "5 first layer: $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_diff.py $D/sppair-tp4-e128-real-plr$N-a $D/sppair-tp4-e128-real-plr$N-b --shards 4 --tol 1e-3 2>&1 | tail -1 | cut -c1-150)"
./ctl.sh stop > /dev/null 2>&1
echo "chain_pull $N done $(date -u +%T)" | tee -a $SUM
