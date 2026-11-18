#!/usr/bin/env bash
# Runs between the pull chain and queue m: the chain's step 3 (16,384-row chunks with the pull flag on top of
# lending + replicated o_proj) again without replica rows and with a smaller pool. With 2 replica rows the four
# ranks left ~3 GB of the shared card for the 16,384-row transients and the first large forward ran out of memory
# (rig capacity; the rungs of queue m carry replica rows with the pull flag at their own sizes). Then queue m.
cd /home/ubuntu/okc-work/serving/rig
N=CE5; S=/work/serving
until grep -q "chain_pull $N done" logs/chain-$N-pull.summary 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
STACK="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj"
MAX_TOTAL_TOKENS=45000 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1" EXTRA_ENV_MORE="RIG_LOG_PULL=1" TAG=-ply$N \
  CHUNK=16384 PGM=640 FLAGS_MORE="$STACK" FLAGS_MORE_B="--layernorm-sp-pull-gather 1" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $S/snap-$N $S/snap-$N 17000,20000 24 > logs/chain-$N-pull.3r.out 2>&1
{
  echo ">>> 3r pair 16K (lending + o_proj, no replica rows, pool 45K): $(grep -v "^n=\|^batch " logs/chain-$N-pull.3r.out | tail -4 | cut -c1-130 | tr '\n' ';')"
  echo ">>> 3r path: $(grep -h "rig: pulled qkv gathers\|rig: expert lending\|rig: replicated o_proj" logs/sppair-tp4-e128h64-ply$N/server-b.log | tail -3 | sed 's/.*rig: //' | cut -c1-70 | tr '\n' ';') out-of-memory lines a / b: $(grep -c "CUDA out of memory" logs/sppair-tp4-e128h64-ply$N/server-a.log) / $(grep -c "CUDA out of memory" logs/sppair-tp4-e128h64-ply$N/server-b.log)"
  echo "chain_pull3r $N done $(date -u +%T)"
} | tee -a logs/chain-$N-pull.summary
exec bash tests/chain/queue_nov16m.sh
