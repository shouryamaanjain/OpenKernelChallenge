#!/usr/bin/env bash
# Soak: online expert rebalancing under concurrent multi-turn load (rig-only). No bitwise reference here (the
# placement changes while requests are in flight); checks that every request completes, that nothing raises,
# and reports how many rebalances ran and how long they took.
#   run_eplb_soak.sh TP TREE MODEL_SUFFIX [CONVS] [TURNS] [FIRST_TOKENS]
# GAIN (default 0) is the rig's gain threshold in permille; FLAGS / PGM / CHUNK as in run_eplb.sh.
set -uo pipefail
TP=$1; TREE=$2; SUFFIX=$3; CONVS=${4:-8}; TURNS=${5:-4}; FIRST=${6:-9000}
RIG=/home/ubuntu/okc-work/serving/rig
NAME=eplb-soak-tp$TP$SUFFIX${TAG:-}
OUT=$RIG/logs/$NAME
mkdir -p $OUT
cd $RIG
./ctl.sh stop > /dev/null 2>&1
MODEL_SUFFIX=$SUFFIX LOAD_FORMAT=auto CHUNKED_PREFILL=${CHUNK:-8192} PREFILL_GRAPH_MAX=${PGM:-2048} RIG_SHARE_EXPERTS=0 \
  MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-200000} LOG=/work/serving/rig/logs/$NAME/server.log \
  EXTRA_ENV="RIG_EPLB_MIN_GAIN_PERMILLE=${GAIN:-0} RIG_DUMP_PLACEMENT=/work/serving/rig/logs/$NAME/placement.json SGLANG_EXPERT_LOCATION_UPDATER_CANARY=1 ${EXTRA_ENV_MORE:-}" \
  nohup ./launch.sh $TP 5 $TREE ${FLAGS:-} --enable-eplb --eplb-algorithm swap --eplb-rebalance-num-iterations 8 \
  --expert-distribution-recorder-buffer-size 8 > /dev/null 2>&1 &
sleep 40
./ctl.sh wait 30000 1500 || { echo "launch failed"; tail -5 $OUT/server.log | cut -c1-300; exit 1; }
docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations $CONVS --turns $TURNS --first-tokens $FIRST \
  --turn-tokens 800 --max-tokens 64 --json /work/serving/rig/logs/$NAME/load.json > $OUT/load.out 2>&1
tail -6 $OUT/load.out | cut -c1-220
echo "rebalances: $(( $(grep -c 'rebalance end' $OUT/server.log) / TP )); updates: $(grep -c 'expert location update' $OUT/server.log); slots moved: $(grep -o 'expert location update: .*' $OUT/server.log | awk '{s += $6} END {print s + 0}')"
echo "rebalance times (rank 0): $(grep 'TP0 EP0.*rebalance end' $OUT/server.log | grep -o 'time=[0-9.]*s' | tr '\n' ' ' | cut -c1-300)"
echo "tracebacks: $(grep -c Traceback $OUT/server.log); errors in load: $(grep -ci 'error\|failed' $OUT/load.out)"
./ctl.sh stop > /dev/null 2>&1
echo "SOAK done $(date -u +%T)"
