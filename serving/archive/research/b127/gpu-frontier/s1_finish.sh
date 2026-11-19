#!/usr/bin/env bash
# Finishes research/b125/pair_scores.sh c on tree-cand31 (its host wrapper, my driver, was killed at ~21:54 UTC by the
# agent harness; the server and the client inside okc-serve kept running). Run INSIDE rig/gpu_slot.sh: waits for the
# client, then does exactly pair_scores.sh's tail (stop, cmp_scores, lookup_steps ranks, status line).
S=/home/ubuntu/okc-work/serving; RIG=$S/rig; W=/work/serving/rig; B=/work/serving/research/b119; B5=/work/serving/research/b125
kind=c; tree=/work/serving/research/b125/q31/tree-cand31; NAME=b125-scores; OUT=$RIG/logs/$NAME
st() { echo "b125-scores $kind $(basename $tree): $1 $(date -u +%T)" >> $RIG/logs/chain-pl.status; }
end=$(( $(date +%s) + ${WAIT_S:-1200} ))
while docker exec okc-serve pgrep -f "lookup_client.py record $W/logs/$NAME/rec-$kind.json" > /dev/null 2>&1; do
  (( $(date +%s) > end )) && { echo "client still running after the wait: stopping anyway"; break; }
  sleep 10
done
S_=$OUT/server-$kind.log
tb=$(grep -ac Traceback $S_); hookfail=$(grep -ac "B125_SCORES failed" $S_); hookon=$(grep -ac "B125_SCORES: recording" $S_)
complete=$(python3 -c "import json; d = json.load(open('$OUT/rec-$kind.json')); print(len(d['calls']), 'calls', 'complete' if d.get('complete') else 'INCOMPLETE')" 2> /dev/null || echo "rec-$kind.json unreadable")
cd $RIG && ./ctl.sh stop > /dev/null 2>&1
res=$(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 $B5/cmp_scores.py $W/kv/$NAME-$kind-scores 2>&1 | tail -3 | tr '\n' ' ')
props=$(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 $B/lookup_steps.py ranks $W/kv/$NAME-$kind-drafts 2>&1 | tail -1)
st "host wrapper killed at 21:54 (agent harness), client ran on inside the container: record $complete; hook lines $hookon, hook failures $hookfail, tracebacks $tb; SCORES: $res | PROPOSALS: $props"
echo "done $(date -u +%T)"
