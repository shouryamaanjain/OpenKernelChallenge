#!/usr/bin/env bash
# b125 (main thread, Nov 19): the L1 server of research/b119/pair_lookup.sh (4 ranks, 6-layer real-like NVFP4 model,
# lending + pull, one replica row, lookup ON) with the B125_SCORES hook: every rank records a digest of the lattice
# scores at every verify step. Then a CPU comparison of the ranks. Answers audit finding R1: are the scores that the
# lookup's gates read bit-identical on every TP rank?
#   rig/gpu_slot.sh b125-scores bash research/b125/pair_scores.sh s|c [CAND_TREE]   (s = simulated acceptance, c = real)
set -uo pipefail
S=/home/ubuntu/okc-work/serving; RIG=$S/rig; W=/work/serving/rig; B=/work/serving/research/b119; B5=/work/serving/research/b125
kind=${1:-s}; tree=${2:-$B/tree-cand26}
NAME=b125-scores2; OUT=$RIG/logs/$NAME; mkdir -p $OUT
st() { echo "b125-scores2 $kind $(basename $tree): $1 $(date -u +%T)" >> $RIG/logs/chain-pl.status; }
acc=""; cargs=""; [[ $kind == s ]] && { cargs="--sim"; acc=4.05; }
cd $RIG
export RIG_LAZY=1
./ctl.sh stop > /dev/null 2>&1
docker exec okc-serve rm -rf $W/kv/$NAME-$kind-drafts $W/kv/$NAME-$kind-scores
FLAGS="--layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 1"
ENVB="PYTHONPATH=$B5/shim2:$tree/python B119_DRAFTS=$W/kv/$NAME-$kind-drafts B125_SCORES=$W/kv/$NAME-$kind-scores RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_SEED_DRAFT=1 RIG_MIN_PART_TOKENS=2048 RIG_LOG_PIPELINE=1 RIG_LOG_REPLICAS=1"
t0=$(date +%s)
ACC_LEN=$acc MODEL_SUFFIX=-e128-real LOAD_FORMAT=auto RIG_SHARE_EXPERTS=0 CHUNKED_PREFILL=9216 PREFILL_GRAPH_MAX=640 \
  MAX_TOTAL_TOKENS=60000 LOG=$W/logs/$NAME/server-$kind.log EXTRA_ENV="$ENVB" \
  nohup ./launch.sh 4 6 $tree --enable-layernorm-sp --layernorm-sp-min-tokens 1024 --max-prefill-tokens 9216 $FLAGS > /dev/null 2>&1 &
sleep 40
if ! ./ctl.sh wait 30000 1500; then
  st "LAUNCH FAILED after $(( $(date +%s) - t0 ))s: $(grep -a -m1 -A6 Traceback $OUT/server-$kind.log | tail -3 | tr '\n' ' ' | cut -c1-300)"
  ./ctl.sh stop > /dev/null 2>&1; exit 1
fi
ready_s=$(( $(date +%s) - t0 ))
timeout 1500 docker exec okc-serve python3 $B/lookup_client.py record $W/logs/$NAME/rec-$kind.json --drafts $W/kv/$NAME-$kind-drafts $cargs 2>&1 | cut -c1-160
rc=${PIPESTATUS[0]}
S_=$OUT/server-$kind.log
tb=$(grep -ac Traceback $S_); hookfail=$(grep -ac "B125_SCORES failed" $S_); hookon=$(grep -ac "B125_SCORES: recording" $S_)
./ctl.sh stop > /dev/null 2>&1
res=$(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 $B5/cmp_scores2.py $W/kv/$NAME-$kind-scores 2>&1 | tail -3 | tr '\n' ' ')
props=$(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 $B/lookup_steps.py ranks $W/kv/$NAME-$kind-drafts 2>&1 | tail -1)
st "client exit $rc after $(( $(date +%s) - t0 ))s (ready ${ready_s}s); hook lines $hookon, hook failures $hookfail, tracebacks $tb; SCORES: $res | PROPOSALS: $props"
exit $rc
