#!/usr/bin/env bash
# b114 exactness pair, parameterized copy of pair.sh (env NAME MODEL LOADF XENV LENGTHS): (run inside rig/gpu_slot.sh; rig-only): snap-PL9q12 (A, reference) against snap-PL9q13 (B), then
# the poison tree (P: skipped parts return NaN as the last layer's output) and the skip-all negative control (N).
# 6-layer real-like NVFP4 model (-e128-real: its LAST layer is not tapped by the drafter, so the skip can act), TP4,
# lending + pull + FOUR replica rows, three-part passes at the rig's scale (9,216-row passes as 3 x 3,072, last part
# >= 2,048 rows), same drafter (RIG_SEED_DRAFT=1). Per tree: rank 0's KV writes of 64+ rows (target + draft pools),
# the drafter's proposals at every verify step, greedy answers of fixed prompts (sp_compare), the prefix-reuse
# scenario (draft_window_client) and the later-turn scenario (turns_client, case D).
#   pair.sh [TREES]      default "a b p n"
set -uo pipefail
S=/home/ubuntu/okc-work/serving; RIG=$S/rig; W=/work/serving/rig; B114=/work/serving/research/b114
cd $RIG
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
declare -A TREE=([a]=/work/serving/snap-PL9q12 [b]=/work/serving/snap-PL9q13 [p]=$B114/tree-poison [n]=$B114/tree-skipall [c]=$B114/tree-q13b [q]=$B114/tree-q13b-poison)
NAME=${NAME:-b114-pair2}; OUT=$RIG/logs/$NAME; mkdir -p $OUT
export RIG_LAZY=1
FLAGS="--layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 4"
ENVB="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_SEED_DRAFT=1 RIG_MIN_PART_TOKENS=2048 RIG_LOG_PIPELINE=1 RIG_LOG_REPLICAS=1 ${XENV:-}"
for kind in ${1:-a b p n}; do
  tree=${TREE[$kind]}
  ./ctl.sh stop > /dev/null 2>&1
  docker exec okc-serve rm -rf $W/kv/$NAME-$kind $W/kv/$NAME-$kind-p1 $W/kv/$NAME-$kind-drafts
  MODEL_SUFFIX=${MODEL:--e128-real} LOAD_FORMAT=${LOADF:-auto} RIG_SHARE_EXPERTS=0 CHUNKED_PREFILL=9216 PREFILL_GRAPH_MAX=640 \
    MAX_TOTAL_TOKENS=60000 LOG=$W/logs/$NAME/server-$kind.log \
    EXTRA_ENV="RIG_DUMP_KV=$W/kv/$NAME-$kind RIG_DUMP_DRAFTS=$W/kv/$NAME-$kind-drafts $ENVB" \
    nohup ./launch.sh 4 6 $tree --enable-layernorm-sp --layernorm-sp-min-tokens 1024 --max-prefill-tokens 9216 $FLAGS > /dev/null 2>&1 &
  sleep 40
  if ! ./ctl.sh wait 30000 1500; then echo "launch $kind failed"; tail -5 $OUT/server-$kind.log | cut -c1-300; continue; fi
  docker exec okc-serve python3 $W/tests/sp_compare.py record $W/logs/$NAME/rec-$kind.json --lengths ${LENGTHS:-12300,9000,2x4500,4x3000,300} --new 128 2>&1 | tail -8 | cut -c1-160
  docker exec okc-serve cp -r $W/kv/$NAME-$kind $W/kv/$NAME-$kind-p1
  if [[ $kind != n ]]; then
    docker exec okc-serve python3 $W/tests/draft_window_client.py record $W/logs/$NAME/win-$kind.json --long 9000 2>&1 | tail -8 | cut -c1-160
    docker exec okc-serve python3 $B114/turns_client.py record $W/logs/$NAME/turns-$kind.json --new 64 2>&1 | tail -9 | cut -c1-160
  fi
  # one more prompt: flushes the draft recording
  docker exec okc-serve python3 $W/tests/sp_compare.py record $W/logs/$NAME/last-$kind.json --lengths 700 --new 8 2>&1 | tail -1 | cut -c1-120
  echo "$kind ($tree): tracebacks $(grep -c Traceback $OUT/server-$kind.log); KV writes $(docker exec okc-serve bash -c "ls $W/kv/$NAME-$kind | wc -l"); pipelined-pass log lines $(grep -c 'rig: pipelined pass' $OUT/server-$kind.log); part lines $(grep -c 'b114: part' $OUT/server-$kind.log); skipped parts $(grep -c 'b114: part.*tail False' $OUT/server-$kind.log); kv-only calls $(grep -c 'b114: kv only' $OUT/server-$kind.log); lending $(grep -ao "rig: expert lending.*" $OUT/server-$kind.log | tail -1); replicas $(grep -aci 'replica' $OUT/server-$kind.log)"
done
./ctl.sh stop > /dev/null 2>&1
for kind in b p n c q; do
  [[ -f $OUT/rec-$kind.json ]] || continue
  echo "=== $kind against a"
  echo "--- KV writes (fixed prompts)"
  docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 $W/tests/cmp_kv.py $W/kv/$NAME-a-p1 $W/kv/$NAME-$kind-p1
  echo "--- answers (fixed prompts)"
  docker exec okc-serve python3 $W/tests/sp_compare.py diff $W/logs/$NAME/rec-a.json $W/logs/$NAME/rec-$kind.json
  [[ $kind == n ]] && continue
  echo "--- KV writes (all phases)"
  docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 $W/tests/cmp_kv.py $W/kv/$NAME-a $W/kv/$NAME-$kind
  echo "--- prefix reuse scenario"
  docker exec okc-serve python3 $W/tests/draft_window_client.py diff $W/logs/$NAME/win-a.json $W/logs/$NAME/win-$kind.json
  echo "--- later turns (case D)"
  docker exec okc-serve python3 $B114/turns_client.py diff $W/logs/$NAME/turns-a.json $W/logs/$NAME/turns-$kind.json
  echo "--- drafter proposals (all phases)"
  docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 $W/tests/cmp_drafts.py $W/kv/$NAME-a-drafts $W/kv/$NAME-$kind-drafts
  docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/research/b104/draft_steps.py $W/kv/$NAME-a-drafts $W/kv/$NAME-$kind-drafts
done
echo "PAIR done $(date -u +%T)"
