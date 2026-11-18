#!/usr/bin/env bash
# run_sp.sh NAME TP "extra flags"   -> launches wt-sp at TP ranks (5 layers, 256 experts), records sp_compare answers
NAME=$1; TP=$2; EXTRA=${3:-}
cd /home/ubuntu/okc-work/serving/rig
./ctl.sh stop >/dev/null 2>&1
MODEL_SUFFIX=-none CHUNKED_PREFILL=${CHUNK:-8192} PREFILL_GRAPH_MAX=${PGM:-512} MAX_TOTAL_TOKENS=${MTT:-60000} \
  LOG=/work/serving/rig/logs/sp-$NAME.log ./launch.sh $TP 5 ${TREE:-/work/serving/wt-sp} $EXTRA > /tmp/sp-$NAME-launch.out 2>&1 &
sleep 30
./ctl.sh wait 30000 ${WAIT:-2400} || { tail -40 logs/sp-$NAME.log | cut -c1-400; exit 1; }
docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/sp-$NAME.json --lengths ${LENGTHS:-300,5000,9000} --new ${NEW:-24}
rc=$?
grep -c "Prefill batch" logs/sp-$NAME.log
./ctl.sh stop
exit $rc
