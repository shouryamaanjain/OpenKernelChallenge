#!/usr/bin/env bash
# Queue 59b (after pl62; pl59 died in graph capture, the debug shim read a value back there; low priority, the tree is not a candidate without the user's go-ahead): where do wt-pl9r's
# zero draft-context rows come from (pl44b: rows 6,943-8,191 of the 9,000-token prompt's two-part 8,192-row pass)?
# One launch of wt-pl9r as in the pair (TP4, 6 layers, real-like weights, lending + pull, two 4,096-row parts) with
# RIG_DEBUG_TAPS=1 RIG_LOG_PLAN=1, the 9,000- and 3 x 3,000-token prompts; rank 0's lines per layer loop and pass.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl62 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
W=/work/serving/rig; L=$W/logs/debug-taps-r.log
MODEL_SUFFIX=-e128-real LOAD_FORMAT=auto RIG_SHARE_EXPERTS=0 CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=640 MAX_TOTAL_TOKENS=40000 LOG=$L \
  EXTRA_ENV="RIG_DEBUG_TAPS=1 RIG_LOG_PLAN=1 RIG_LOG_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LEND_MIN_TOKENS=1024" \
  nohup ./launch.sh 4 6 /work/serving/wt-pl9r --enable-layernorm-sp --layernorm-sp-min-tokens 1024 --max-prefill-tokens 8192 \
  --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull > /dev/null 2>&1 &
sleep 40
if ./ctl.sh wait 30000 1500; then
  docker exec okc-serve python3 $W/tests/sp_compare.py record $W/logs/debug-taps-r.json --lengths 9000,3x3000 --new 8 > logs/debug-taps-r.out 2>&1
  st "pl59b wt-pl9r taps debug: $(grep -c 'rig: debug taps: pipelined pass' logs/debug-taps-r.log) pipelined passes | $(grep -h 'rig: debug taps: pipelined pass' logs/debug-taps-r.log | sed 's/^.*rig: debug taps: //' | head -3 | cut -c1-420 | tr '\n' '|') | layer loops: $(grep -h 'rig: debug taps: layers over' logs/debug-taps-r.log | sed 's/^.*rig: debug taps: //' | head -8 | cut -c1-170 | tr '\n' '|')"
else
  st "pl59b wt-pl9r taps debug: launch failed: $(grep -m2 'Error' logs/debug-taps-r.log | cut -c1-200)"
fi
./ctl.sh stop > /dev/null 2>&1
st "queue pl59b done"
