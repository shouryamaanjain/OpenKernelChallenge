#!/usr/bin/env bash
# Later-turn TTFT at 1 user through the judge's request path, split by server stage (rig-only): one rank-shaped rank
# (16 heads, 2 KV heads, 32 experts), /generate with input_ids, per-request time stats from the server.
#   run_later_turn_anatomy.sh LAYERS TREE [CONTEXTS] [TURNS]      e.g. run_later_turn_anatomy.sh 5 /work/serving/wt-b
# Output: rig/logs/anatomy-L<LAYERS>.out (client lines with the server's stamps) and rig/logs/anatomy-L<LAYERS>/server.log.
# Comparing 5 and 20 layers separates the per-layer GPU time from everything else.
set -uo pipefail
NL=$1; TREE=$2; CTX=${3:-10000,40000,74160}; TURNS=${4:-5}
RIG=/home/ubuntu/okc-work/serving/rig
OUT=$RIG/logs/anatomy-L$NL; mkdir -p $OUT; cd $RIG
./ctl.sh stop > /dev/null 2>&1
MODEL_SUFFIX=-rank32 CHUNKED_PREFILL=16384 LOG=/work/serving/rig/logs/anatomy-L$NL/server.log \
  nohup ./launch.sh 1 $NL $TREE --enable-metrics --enable-request-time-stats-logging > /dev/null 2>&1 &
sleep 30
./ctl.sh wait 30000 1500 || { echo "launch failed"; tail -5 $OUT/server.log | cut -c1-300; exit 1; }
docker exec okc-serve python3 /work/serving/rig/bench/later_turn_anatomy.py --contexts $CTX --turns $TURNS > $RIG/logs/anatomy-L$NL.out 2>&1
tail -40 $RIG/logs/anatomy-L$NL.out | cut -c1-400
echo "tracebacks: $(grep -c Traceback $OUT/server.log)"
./ctl.sh stop > /dev/null 2>&1
echo "ANATOMY L$NL done $(date -u +%T)"
