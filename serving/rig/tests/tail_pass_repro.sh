#!/usr/bin/env bash
# Does a tree hang on the first-turn tail pass of a lone request? (rig-only; the Nov 16 scored run of patch-U hung on
# the judge.) At one user every first turn of 74,160 tokens ends with a pass of 8,624 rows run alone: an SP pass with
# lending (>= 8,192 rows in S2 / U), padding rows (8,624 is not a multiple of the layout's 32) and, with 16,384-token
# chunks, two sub-blocks. 4 ranks, judge-like flags (16,384-token chunks, prefill graphs to 2,048 rows, SP from 4,096
# rows), forced loans.
#   tail_pass_repro.sh TREE [FLAGS...]      env LENGTHS (default 8624,25008,12000,8624), MODEL (-e128h64), WAIT_S (240)
set -uo pipefail
T=$1; shift
cd /home/ubuntu/okc-work/serving/rig
N=tail-$(basename $T)${TAG:-}; OUT=logs/$N; mkdir -p $OUT
./ctl.sh stop > /dev/null 2>&1
MODEL_SUFFIX=${MODEL:--e128h64} CHUNKED_PREFILL=16384 PREFILL_GRAPH_MAX=640 MAX_TOTAL_TOKENS=${KV:-60000} \
  LOG=/work/serving/rig/logs/$N/server.log EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_SP_PIPELINE=1 ${EXTRA_ENV:-}" \
  nohup ./launch.sh 4 5 $T --enable-layernorm-sp --min-free-slots-delay 12 --cuda-graph-max-bs-decode 8 "$@" > /dev/null 2>&1 &
sleep 40
./ctl.sh wait 30000 1500 || { echo "launch failed"; tail -5 $OUT/server.log | cut -c1-300; exit 1; }
for len in $(echo ${LENGTHS:-8624,25008,12000,8624} | tr , ' '); do
  t0=$(date +%s)
  timeout ${WAIT_S:-240} docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/$N/rec-$len.json \
    --lengths $len --new 8 > $OUT/rec-$len.out 2>&1
  rc=$?
  echo "prompt $len: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG (no answer)' ) $(tail -1 $OUT/rec-$len.out | cut -c1-120)"
  [[ $rc == 124 ]] && break
done
grep -h "Prefill batch" $OUT/server.log | tail -8 | cut -c1-200
echo "lending log: $(grep -h 'rig: expert lending' $OUT/server.log | tail -1 | cut -c1-160)"
echo "tracebacks: $(grep -c Traceback $OUT/server.log)"
[[ ${KEEP:-0} == 1 ]] || ./ctl.sh stop > /dev/null 2>&1
echo "TAIL REPRO $N done $(date -u +%T)"
