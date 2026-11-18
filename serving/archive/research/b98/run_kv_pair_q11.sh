#!/usr/bin/env bash
# Two trees must write the same KV, propose the same drafts and answer the same (rig-only): for trees that leave out
# work nothing reads (wt-pl9r: draft context outside the drafter's window, the last layer's FFN where no logits are
# taken). Launches each tree at TP ranks on a model whose LAST layer the drafter does not tap, records
#   1. greedy continuations + first-token top logprobs of fixed prompts (sp_compare.py),
#   2. every KV write of 64+ rows on rank 0 (RIG_DUMP_KV; target and draft pools),
#   3. the drafter's proposals of every verify step (RIG_DUMP_DRAFTS),
#   4. the prefix-reuse scenario (draft_window_client.py),
# and compares. Tree A is the reference.
#   run_kv_pair.sh TP NLAYERS MODEL_SUFFIX TREE_A TREE_B [LENGTHS] [NEW]
# (research/b98 copy of rig/tests/run_kv_pair.sh: SHARE=1 aliases the experts of layers of one class, as launch.sh does by default at TP > 1)
# Env: SHARE (0) CHUNK (8192) PGM (640) MAX_TOTAL_TOKENS (40000) TAG FLAGS (pipeline flags, both trees) EXTRA_ENV_BOTH LONG (9000)
set -uo pipefail
TP=$1; NL=$2; SUFFIX=$3; A=$4; B=$5; LENGTHS=${6:-12300,9000,3x3000,300}; NEW=${7:-24}
RIG=/home/ubuntu/okc-work/serving/rig
NAME=kvpair-tp$TP-L$NL$SUFFIX${TAG:-}
OUT=$RIG/logs/$NAME; mkdir -p $OUT; cd $RIG
W=/work/serving/rig
for kind in a b; do
  tree=$A; [[ $kind == b ]] && tree=$B
  ./ctl.sh stop > /dev/null 2>&1
  docker exec okc-serve rm -rf $W/kv/$NAME-$kind $W/kv/$NAME-$kind-p1 $W/kv/$NAME-$kind-drafts
  MODEL_SUFFIX=$SUFFIX LOAD_FORMAT=${LOAD_FORMAT:-auto} RIG_SHARE_EXPERTS=${SHARE:-0} CHUNKED_PREFILL=${CHUNK:-8192} PREFILL_GRAPH_MAX=${PGM:-640} \
    MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-40000} LOG=$W/logs/$NAME/server-$kind.log \
    EXTRA_ENV="RIG_DUMP_KV=$W/kv/$NAME-$kind RIG_DUMP_DRAFTS=$W/kv/$NAME-$kind-drafts RIG_LOG_PLAN=1 RIG_LOG_PIPELINE=1 ${EXTRA_ENV_BOTH:-}" \
    nohup ./launch.sh $TP $NL $tree --enable-layernorm-sp --layernorm-sp-min-tokens 1024 --max-prefill-tokens ${CHUNK:-8192} ${FLAGS:-} > /dev/null 2>&1 &
  sleep 40
  ./ctl.sh wait 30000 1500 || { echo "launch $kind failed"; tail -5 $OUT/server-$kind.log | cut -c1-300; exit 1; }
  docker exec okc-serve python3 $W/tests/sp_compare.py record $W/logs/$NAME/rec-$kind.json --lengths $LENGTHS --new $NEW 2>&1 | tail -6 | cut -c1-160
  docker exec okc-serve cp -r $W/kv/$NAME-$kind $W/kv/$NAME-$kind-p1
  docker exec okc-serve python3 $W/tests/draft_window_client.py record $W/logs/$NAME/win-$kind.json --long ${LONG:-9000} 2>&1 | tail -8 | cut -c1-160
  # one more prompt: flushes the draft recording
  docker exec okc-serve python3 $W/tests/sp_compare.py record $W/logs/$NAME/last-$kind.json --lengths 700 --new 8 2>&1 | tail -1 | cut -c1-120
  echo "$kind ($tree): tracebacks $(grep -c Traceback $OUT/server-$kind.log); KV writes $(docker exec okc-serve bash -c "ls $W/kv/$NAME-$kind-p1 | wc -l"); pipelined passes $(grep -c 'rig: pipelined pass' $OUT/server-$kind.log); plan lines $(grep -c 'rig: pass plan' $OUT/server-$kind.log)"
done
./ctl.sh stop > /dev/null 2>&1
grep -h "rig: pass plan" $OUT/server-b.log | sed 's/^.*rig: pass plan: //' | cut -c1-230 | head -40
echo "--- KV writes (phase 1)"
docker exec okc-serve python3 $W/tests/cmp_kv.py $W/kv/$NAME-a-p1 $W/kv/$NAME-b-p1
echo "--- answers (phase 1)"
docker exec okc-serve python3 $W/tests/sp_compare.py diff $W/logs/$NAME/rec-a.json $W/logs/$NAME/rec-b.json
echo "--- prefix reuse scenario"
docker exec okc-serve python3 $W/tests/draft_window_client.py diff $W/logs/$NAME/win-a.json $W/logs/$NAME/win-b.json
echo "--- drafter proposals (all phases)"
docker exec okc-serve python3 $W/tests/cmp_drafts.py $W/kv/$NAME-a-drafts $W/kv/$NAME-b-drafts
echo "KVPAIR done $(date -u +%T)"
