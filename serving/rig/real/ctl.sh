#!/usr/bin/env bash
# Helpers around the paged real-model server in okc-real (run on the host).
#   ctl.sh wait [PORT] [TIMEOUT_S]     block until /health answers (or the server dies)
#   ctl.sh stop                        kill the server in okc-real, wait until the GPU is free
#   ctl.sh chat "prompt" [MAX] [RID]   one chat completion, temperature 0, current_date pinned (PORT env)
#   ctl.sh log                         tail the newest server log
set -uo pipefail
cmd=${1:-}; shift || true
RIG=/home/ubuntu/okc-work/serving/rig/real
case $cmd in
  wait)
    PORT=${1:-30100}; T=${2:-3600}; t0=$(date +%s)
    while :; do
      if docker exec okc-real curl -sf -m 5 "http://127.0.0.1:$PORT/model_info" >/dev/null 2>&1; then
        echo "ready after $(( $(date +%s) - t0 ))s"; exit 0; fi
      if (( $(date +%s) - t0 > 30 )) && ! docker exec okc-real pgrep -f "sglang.launch_server" >/dev/null; then
        echo "server process gone after $(( $(date +%s) - t0 ))s"; exit 1; fi
      (( $(date +%s) - t0 > T )) && { echo "timeout"; exit 1; }
      sleep 10
    done ;;
  stop)
    docker exec okc-real bash -lc 'pkill -INT -f "sglang.launch_server"; sleep 5; pkill -9 -f "sglang.launch_server"; pkill -9 -f "sglang::"; true'
    for i in $(seq 1 60); do
      left=$(docker exec okc-real pgrep -r RSD -f "sglang" | wc -l)
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
      [[ $left -eq 0 && $used -lt 200 ]] && { echo "GPU free (${used} MiB used)"; exit 0; }
      sleep 2
    done
    echo "GPU still has ${used} MiB in use"; nvidia-smi; exit 1 ;;
  chat)
    P=${1:-"Hello"}; MT=${2:-64}; RID=${3:-}; PORT=${PORT:-30100}
    # current_date is pinned: the Muse template otherwise renders today's date into the system prompt
    body=$(python3 -c 'import json,sys; b={"model":"default","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0,"chat_template_kwargs":{"current_date":"2026-11-12"}}
if sys.argv[3]: b["rid"]=sys.argv[3]
print(json.dumps(b))' "$P" "$MT" "$RID")
    docker exec okc-real curl -s -m 7200 -w '\n%{time_total}\n' "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H 'Content-Type: application/json' -d "$body" | python3 -c '
import sys,json
raw=sys.stdin.read().rstrip("\n"); body,_,t=raw.rpartition("\n")
try:
    d=json.loads(body); m=d["choices"][0]["message"]
    print("usage", d.get("usage")); print("finish", d["choices"][0].get("finish_reason")); print("time_s", t)
    if m.get("reasoning_content"): print("--- reasoning:"); print(m["reasoning_content"])
    print("--- content:"); print(m.get("content"))
except Exception as e: print(raw[:3000])
' ;;
  log)
    ls -t $RIG/logs/server-*.log | head -1 | xargs tail -n ${1:-40} ;;
  *) sed -n 2,6p "$0"; exit 2 ;;
esac
