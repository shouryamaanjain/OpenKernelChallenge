#!/usr/bin/env bash
# Two trees must answer identically (rig-only): launch each on the same model, record greedy continuations of
# fixed prompts (prefill + speculative decode), compare.
#   run_tree_pair.sh TP MODEL_SUFFIX TREE_A TREE_B [LENGTHS] [NEW_TOKENS]      FLAGS / CHUNKED_PREFILL / PREFILL_GRAPH_MAX pass through
set -uo pipefail
TP=$1; SUFFIX=$2; A=$3; B=$4; LENGTHS=${5:-300,1300,6000,4x800}; NEW=${6:-96}
RIG=/home/ubuntu/okc-work/serving/rig
NAME=pair-tp$TP$SUFFIX${TAG:-}
OUT=$RIG/logs/$NAME; mkdir -p $OUT; cd $RIG
for kind in a b; do
  tree=$A; [[ $kind == b ]] && tree=$B
  ./ctl.sh stop > /dev/null 2>&1
  MODEL_SUFFIX=$SUFFIX LOAD_FORMAT=${LOAD_FORMAT:-dummy} LOG=/work/serving/rig/logs/$NAME/server-$kind.log \
    nohup ./launch.sh $TP 5 $tree ${FLAGS:-} > /dev/null 2>&1 &
  sleep 40
  ./ctl.sh wait 30000 1500 || { echo "launch $kind failed"; tail -5 $OUT/server-$kind.log | cut -c1-300; exit 1; }
  docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/$NAME/rec-$kind.json \
    --lengths $LENGTHS --new $NEW 2>&1 | tail -4 | cut -c1-160
  echo "$kind ($tree): tracebacks $(grep -c Traceback $OUT/server-$kind.log)"
done
./ctl.sh stop > /dev/null 2>&1
docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py diff /work/serving/rig/logs/$NAME/rec-a.json /work/serving/rig/logs/$NAME/rec-b.json
echo "PAIR done $(date -u +%T)"
