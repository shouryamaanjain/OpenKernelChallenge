#!/usr/bin/env bash
# Server smoke test of the fused verify attention kernel (rig-only): launch, run a multi-turn load, report whether
# the kernel path ran (rig shim RIG_LOG_VERIFY_ATTN), request failures, tracebacks and decode speed.
#   run_verify_attn.sh TP TREE MODEL_SUFFIX [CONVS] [TURNS] [FIRST_TOKENS]     (NOKERNEL=1: stock chain, same tree)
set -uo pipefail
TP=$1; TREE=$2; SUFFIX=$3; CONVS=${4:-8}; TURNS=${5:-3}; FIRST=${6:-9000}
RIG=/home/ubuntu/okc-work/serving/rig
NAME=vattn-tp$TP$SUFFIX${TAG:-}
OUT=$RIG/logs/$NAME
mkdir -p $OUT
cd $RIG
./ctl.sh stop > /dev/null 2>&1
SHIM="RIG_LOG_VERIFY_ATTN=1"; [[ ${NOKERNEL:-0} == 1 ]] && SHIM="RIG_NO_VERIFY_ATTN=1"
MODEL_SUFFIX=$SUFFIX LOAD_FORMAT=${LOAD_FORMAT:-dummy} MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-} \
  LOG=/work/serving/rig/logs/$NAME/server.log EXTRA_ENV="$SHIM ${EXTRA_ENV:-}" \
  nohup ./launch.sh $TP 5 $TREE ${FLAGS:-} > /dev/null 2>&1 &
sleep 40
./ctl.sh wait 30000 1500 || { echo "launch failed"; tail -5 $OUT/server.log | cut -c1-300; exit 1; }
docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations $CONVS --turns $TURNS --first-tokens $FIRST \
  --turn-tokens 800 --max-tokens ${MAXTOK:-96} --json /work/serving/rig/logs/$NAME/load.json > $OUT/load.out 2>&1
tail -6 $OUT/load.out | cut -c1-220
echo "kernel path lines: $(grep -c 'verify attention kernel' $OUT/server.log)"
grep -o 'verify attention kernel: .*' $OUT/server.log | sort | uniq -c | sort -k4n | cut -c1-170 | head -40
echo "tracebacks: $(grep -c Traceback $OUT/server.log); errors in load: $(grep -ci 'error\|failed' $OUT/load.out)"
./ctl.sh stop > /dev/null 2>&1
echo "VATTN done $(date -u +%T)"
