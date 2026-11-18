#!/usr/bin/env bash
# Two trees on the sequence-parallel prefill path must agree (rig-only): launch each at TP ranks with SP on, record
# greedy continuations of fixed prompts and dump the final hidden states of every large prefill forward, compare.
#   run_sp_tree_pair.sh TP MODEL_SUFFIX TREE_A TREE_B [LENGTHS] [NEW_TOKENS]
# Env: CHUNK (8192) PGM (8192) MAX_TOTAL_TOKENS (200000) TAG FLAGS_MORE FLAGS_MORE_B EXTRA_ENV_MORE TOL (hidden_diff
#      tolerance, 0.02)
#      EXTRA_ENV_MORE and FLAGS_MORE_B apply to tree B only (shim switches and flags that tree A may not have);
#      EXTRA_ENV_BOTH to both.
#      REUSE_A=<tag of an earlier run with the same TP, model, flags and lengths>: skip tree A, compare against that run's
#      recordings
# hidden_diff prints the relative L2 error per dump: 0.000e+00 everywhere means bit-identical hidden states.
set -uo pipefail
TP=$1; SUFFIX=$2; A=$3; B=$4; LENGTHS=${5:-300,1300,6000,9000,4x800}; NEW=${6:-48}
RIG=/home/ubuntu/okc-work/serving/rig
NAME=sppair-tp$TP$SUFFIX${TAG:-}
OUT=$RIG/logs/$NAME; mkdir -p $OUT; cd $RIG
REF=$NAME
KINDS="a b"
if [[ -n ${REUSE_A:-} ]]; then REF=sppair-tp$TP$SUFFIX$REUSE_A; KINDS=b; fi
for kind in $KINDS; do
  tree=$A; more=""; flags_b=""
  if [[ $kind == b ]]; then tree=$B; more=${EXTRA_ENV_MORE:-}; flags_b=${FLAGS_MORE_B:-}; fi
  ./ctl.sh stop > /dev/null 2>&1
  docker exec okc-serve rm -rf /work/serving/rig/hid/$NAME-$kind
  MODEL_SUFFIX=$SUFFIX LOAD_FORMAT=${LOAD_FORMAT:-dummy} CHUNKED_PREFILL=${CHUNK:-8192} PREFILL_GRAPH_MAX=${PGM:-8192} \
    MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-200000} LOG=/work/serving/rig/logs/$NAME/server-$kind.log \
    EXTRA_ENV="RIG_DUMP_HIDDEN=/work/serving/rig/hid/$NAME-$kind ${EXTRA_ENV_BOTH:-} $more" \
    nohup ./launch.sh $TP 5 $tree --enable-layernorm-sp --layernorm-sp-min-tokens 1024 ${FLAGS_MORE:-} $flags_b > /dev/null 2>&1 &
  sleep 40
  ./ctl.sh wait 30000 1500 || { echo "launch $kind failed"; tail -5 $OUT/server-$kind.log | cut -c1-300; exit 1; }
  docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/$NAME/rec-$kind.json \
    --lengths $LENGTHS --new $NEW 2>&1 | tail -4 | cut -c1-160
  echo "$kind ($tree): tracebacks $(grep -c Traceback $OUT/server-$kind.log); hidden dumps $(grep -c 'saved /work' $OUT/server-$kind.log)"
done
./ctl.sh stop > /dev/null 2>&1
echo "pipelined-path log lines (tree b): $(grep -c 'pipelined SP collective path active' $OUT/server-b.log)"
docker exec okc-serve python3 /work/serving/rig/tests/hidden_diff.py /work/serving/rig/hid/$REF-a /work/serving/rig/hid/$NAME-b \
  --shards $TP --tol ${TOL:-0.02}
docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py diff /work/serving/rig/logs/$REF/rec-a.json /work/serving/rig/logs/$NAME/rec-b.json
echo "SPPAIR done $(date -u +%T)"
