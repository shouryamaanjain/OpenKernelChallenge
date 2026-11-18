#!/usr/bin/env bash
# Queue 38 (after pl37): tonight's flag set under a KV pool that is too small, WITHOUT the host tier (NO_HICACHE=1):
# an overflow is now a recompute instead of a host reload (delta audit of Nov 17). Not expected on the judge
# (pool ~3.04M tokens against ~2.75M), but it must neither hang nor fail requests if it happens.
#   PL9q1 (the tree that may be submitted tonight; same overflow code as PL9p), lending + pull, two 8,192-row parts; pool 60,000 tokens; rungs whose conversations together need
#   ~1.9x the pool (8 x 14,000) and ~1.6x (16 x 6,000) at their end; a last rung that fits.
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9q1
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl41 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
PLAN="8:9000:6:753:0.5 16:1500:6:600:0.3 2:20000:6:753:0" KV=60000 CHUNK=16384 RUNG_S=1800 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" \
  tests/varied_mem.sh $T ovf --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-PL9q1-ovf.out 2>&1
S=logs/varied-snap-PL9q1-ovf/server.log; O=logs/varied-PL9q1-ovf.out
st "pl38 PL9q1 without the host tier, pool 60,000 tokens against rungs needing ~112,000 / ~96,000 / ~50,000: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); hung $(grep -c 'HUNG\|exit 124' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); retract lines $(grep -c -i 'retract' $S); full token usage max $(grep -o 'full token usage: [0-9.]*' $S | awk '{print $4}' | sort -n | tail -1); cached-token zero on later turns $(grep -c '#cached-token: 0,' $S); $(grep '^rung' $O | sed 's/^rung //' | cut -c1-100 | tr '\n' ';' | cut -c1-420)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl38 done"
