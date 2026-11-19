#!/usr/bin/env bash
# b127 copy of research/b118/live_ab2.sh for the U8 CONSENSUS rule: constants incl. FORK_AGREE / FORK_SPLIT, check = research/b127/consensus-ref/live_check3.py --tree (report + consts in research/b127/consensus-ref/). Run: rig/gpu_slot.sh b127-L bash research/b127/consensus-ref/live_ab3.sh TREE TAG
# Original header (live_ab2.sh, live_ab.sh):
# b115 job L: end-to-end A/B of a candidate tree's DFlash lookup kernel through the LIVE worker (replay server, policy
# "model": the real draft -> lookup apply -> verify path, verify counts from the server). Run inside a GPU slot:
#   rig/gpu_slot.sh b115-L bash research/b115/live_ab.sh /home/ubuntu/okc-work/serving/research/b119/tree-cand [TAG]
# For SGLANG_OPT_DFLASH_LOOKUP = 0 and 1: one replay server on TREE, all fresh1 turns (fresh_driver.py) and the 41
# prompt-record slices of the dense dumps (driver.py --L 1600, same S), policy model, conc 4. Then
#   python3 research/b115/live_check.py TAG   (CPU; also run by this script at the end)
# compares: outputs exact in both; L0 verify counts == offline walk (P0) counts; L1 proposals == offline rule
# (m >= N_MIN and conf_k < CONF_MAX, chain = LZ77 continuation of the latest longest suffix match) step by step on
# the live lattices; L1 verify counts == chooser prediction from the dense dumps. ~8-10 min of GPU.
set -uo pipefail
TREE_HOST=${1:?tree (checkout root or its python/ dir)}
TAG=${2:-$(date -u +%H%M)}
S=/home/ubuntu/okc-work/serving
B=$S/research/b115
CTL=$S/rig/replay/ctl.sh
PORT=${PORT:-30215}
PY=$TREE_HOST
[[ -d $TREE_HOST/python/sglang ]] && PY=$TREE_HOST/python
TREE_C=${PY/#\/home\/ubuntu\/okc-work/\/work}
DLOG=$S/rig/logs/b115-live-$TAG.log
st() { echo "b115-L $TAG $* $(date -u +%T)" | tee -a $DLOG >> $S/rig/logs/chain-pl.status; }
# ---- preflight: the replay shims' anchors must exist in this tree ----
WK=$PY/sglang/srt/speculative/dflash_worker_v2.py
n=$(grep -c '^        verify_input_ids = draft_tokens.reshape(-1)$' $WK)
[[ $n == 1 ]] || { st "PREFLIGHT FAIL: verify_input_ids anchor found $n times in $WK (the replay hook needs exactly 1)"; exit 2; }
grep -q 'def sample_path' $PY/sglang/srt/models/dflash.py || { st "PREFLIGHT FAIL: no CandidateSelector.sample_path"; exit 2; }
grep -q 'class _SelectorDraftSampler' $WK || { st "PREFLIGHT FAIL: no _SelectorDraftSampler"; exit 2; }
grep -q 'SGLANG_OPT_DFLASH_LOOKUP' $PY/sglang/srt/environ.py || { st "PREFLIGHT FAIL: no SGLANG_OPT_DFLASH_LOOKUP in environ.py"; exit 2; }
CONSTS=$(grep -E '^(W|N_MIN|CONF_MAX|CONF_SLOTS|FORK_MIN|FORK_MAX|FORK_AGREE|FORK_SPLIT) = ' $PY/sglang/kernels/ops/speculative/dflash.py | tr '\n' ' ')
st "start tree $TREE_C constants: $CONSTS"
OUT=$S/research/b127/consensus-ref
echo "$CONSTS" > $OUT/live-$TAG.consts
rc=0
for v in 0 1; do
  RUN=live-$TAG-L$v
  export LOG=/work/serving/rig/logs/b115-server-live-$TAG-L$v.log TREE=$TREE_C EXTRA_ENV="SGLANG_OPT_DFLASH_LOOKUP=$v" PORT
  bash $B/launch.sh
  if ! bash $CTL wait $PORT 900 >> $DLOG 2>&1; then
    st "L$v server did not come up (log rig/logs/b115-server-live-$TAG-L$v.log)"
    tail -30 $S/rig/logs/b115-server-live-$TAG-L$v.log >> $DLOG
    bash $CTL stop $PORT >> $DLOG 2>&1
    rc=1
    continue
  fi
  timeout 600 docker exec okc-real python -I /work/serving/research/b115/fresh_driver.py --port $PORT --run $RUN --policy model --conc 4 >> $DLOG 2>&1
  timeout 900 docker exec okc-real python -I /work/serving/research/b115/driver.py --port $PORT --run $RUN --policy model --L 1600 --conc 4 >> $DLOG 2>&1
  if [[ -n ${CHAT_TURNS-t00204/004,t00209/012} ]]; then
    # chat route: /v1/chat/completions with the record's input_ids (require_reasoning is set on this path)
    timeout 300 docker exec okc-real python -I /work/serving/research/b115/chat_driver.py --port $PORT --run live-$TAG-L${v}chat \
      --only ${CHAT_TURNS-t00204/004,t00209/012} >> $DLOG 2>&1
  fi
  if [[ $v == 1 && -n ${BIAS_TURNS-t00204/004,t00209/012} ]]; then
    # veto check: a zero logit bias makes the batch "not plain greedy"; no step may be substituted, reply unchanged
    timeout 300 docker exec okc-real python -I /work/serving/research/b115/fresh_driver.py --port $PORT --run live-$TAG-L1bias \
      --policy model --conc 2 --only ${BIAS_TURNS-t00204/004,t00209/012} --logit-bias '{"5": 0.0}' >> $DLOG 2>&1
    # veto check 2: a stop string that never occurs (requests with stop strings / regexes are vetoed too)
    timeout 300 docker exec okc-real python -I /work/serving/research/b115/fresh_driver.py --port $PORT --run live-$TAG-L1stop \
      --policy model --conc 2 --only ${BIAS_TURNS-t00204/004,t00209/012} --stop '["zzzz-never-occurs"]' >> $DLOG 2>&1
  fi
  bash $CTL stop $PORT >> $DLOG 2>&1
  st "L$v done"
done
python3 $S/research/b127/consensus-ref/live_check3.py $TAG --tree $PY > $OUT/live-$TAG.txt 2>&1
st "check: $(head -3 $OUT/live-$TAG.txt | tr '\n' ' ')  (full: research/b127/consensus-ref/live-$TAG.txt)"
exit $rc
