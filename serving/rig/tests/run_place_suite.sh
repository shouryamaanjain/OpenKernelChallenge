#!/usr/bin/env bash
# Placement validation suite on the rig (run after any change to the static-placement code):
#   1. real-weight slice model (models/muse-L5-real64, 5 real layers, 64 experts), 2 ranks: none / swap / random
#   2. dummy model with a BF16 expert layer 0 (models/muse-L5-e64b-real, built here if missing), 2 ranks: none / swap
# swap must be bit-identical everywhere; random differs only by cross-rank summation order (judge it on the real weights).
#   run_place_suite.sh TREE        e.g. run_place_suite.sh /work/serving/wt-place
set -uo pipefail
TREE=$1
RIG=/home/ubuntu/okc-work/serving/rig
cd $RIG
echo "===== real-weight slice, TP2"
KINDS="none swap random" ./tests/run_place_pair.sh 2 $TREE -real64 64 300,1800 2>&1 | tail -24
if [[ ! -f models/muse-L5-e64b-real/model.safetensors.index.json ]]; then
  ./ctl.sh stop > /dev/null 2>&1
  MODEL_SUFFIX=-e64b CHUNKED_PREFILL=16384 LOG=/work/serving/rig/logs/dump-e64b.log \
    EXTRA_ENV="RIG_DUMP_STATE=/work/serving/rig/models/muse-L5-e64b-real RIG_DUMP_SRC=/work/serving/rig/models/muse-L5-e64b" \
    timeout 900 ./launch.sh 1 5 $TREE > /tmp/dump-e64b.out 2>&1
  grep "RIG_DUMP_STATE: wrote" logs/dump-e64b.log | cut -c1-160
  docker exec okc-serve python3 /work/serving/rig/real_ckpt_fix.py /work/serving/rig/models/muse-L5-e64b-real 2>&1 | tail -1
  ./ctl.sh stop > /dev/null 2>&1
fi
echo "===== dummy model with a BF16 expert layer, TP2"
KINDS="none swap" ./tests/run_place_pair.sh 2 $TREE -e64b-real 64 300,1800 2>&1 | tail -16
