#!/usr/bin/env bash
# Queue 43 (after pl37, before pl39): pl38 again at half the pass size. pl38 (16,384-row passes, pool 60,000) died of
# the shared card: four ranks at 19.4 GiB of 79.2 before its eighth pass, which then needed one more 1.2 GiB block.
# Before that it had served 11 requests and recomputed two evicted prefixes, so the overflow path ran, but not to
# the end of a rung.
#   PL9q1, tonight's flag set (no host tier, lending + pull), 8,192-row passes as two 4,096-row parts; pool 30,000
#   tokens; rungs whose conversations together need ~2.4x the pool (8 x 9,000) and ~2.4x (16 x 4,600) at their end;
#   a last rung that fits (2 x 13,500).
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9q1
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl49b done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
PLAN="8:4500:6:753:0.5 16:1000:6:600:0.3 2:9000:6:753:0" KV=30000 CHUNK=8192 RUNG_S=1800 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" \
  tests/varied_mem.sh $T ovf2 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull > logs/varied-PL9q1-ovf2.out 2>&1
S=logs/varied-snap-PL9q1-ovf2/server.log; O=logs/varied-PL9q1-ovf2.out
st "pl43 PL9q1 without the host tier, pool 30,000 tokens against rungs needing ~72,000 / ~73,600 / ~27,000, 8,192-row passes: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); hung $(grep -c 'HUNG\|exit 124' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); full token usage max $(grep -o 'full token usage: [0-9.]*' $S | awk '{print $4}' | sort -n | tail -1); later turns recomputed from zero $(grep -h 'Prefill batch' $S | grep -o '#new-token: [0-9]*, #cached-token: [0-9]*' | awk '{n=$2+0; c=$4+0; if (c < 200 && n > 5500) z++} END {print z+0}'); pipelined passes $(grep -c 'rig: pipelined pass' $S); $(grep '^rung' $O | cut -c6-170 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl43 done"
