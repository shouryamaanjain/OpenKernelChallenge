#!/usr/bin/env bash
# ladder helper: one-screen state of the GPU queue and new status lines (read-only).
cd /home/ubuntu/okc-work/serving
date -u +%T
echo "-- last gpu-slot lines"; tail -3 rig/logs/gpu-slot.log
# open slot age
last=$(tail -1 rig/logs/gpu-slot.log)
if [[ $last == *" START "* ]]; then
  ts=$(echo "$last" | cut -c1-20); age=$(( $(date +%s) - $(date -d "$ts" +%s) ))
  echo "-- open slot age: $((age / 60)) min $((age % 60)) s"
fi
echo "-- status lines from line ${1:-540}"; tail -n +${1:-540} rig/logs/chain-pl.status | cut -c1-400 | tail -10
for d in aab3b-cand26 aab3c-cand26 aab3d-cand26 aab27-cand27; do
  [[ -d research/b118/$d ]] && echo "-- $d: runs $(cat research/b118/$d/runs.jsonl 2>/dev/null | wc -l); $(grep -h ' run \|driver exit\|deadline\|did not' research/b118/$d/slot-*.log 2>/dev/null | cut -c1-140 | tail -4 | tr '\n' '|')"
done
ls research/b127/GO-q28 2>/dev/null
