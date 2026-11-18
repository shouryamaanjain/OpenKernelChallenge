#!/usr/bin/env bash
# Small helpers around a rig server (run on the host). okc-serve uses bridge networking and
# the server binds 127.0.0.1 inside the container, so every HTTP call goes through docker exec.
#   ctl.sh wait [PORT] [TIMEOUT_S]   block until /health_generate answers (or the server dies)
#   ctl.sh stop                      kill every sglang server process in okc-serve, wait for GPU memory to free
#   ctl.sh chat [PORT] [MAX_TOKENS]  one non-streaming chat completion (ignore_eos), print usage + timing
#   ctl.sh mem                       per-process GPU memory
set -uo pipefail
cmd=${1:-}; shift || true
case $cmd in
  wait)
    PORT=${1:-30000}; T=${2:-1800}; t0=$(date +%s)
    while :; do
      if docker exec okc-serve curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "ready after $(( $(date +%s) - t0 ))s"; exit 0; fi
      if (( $(date +%s) - t0 > 60 )) && ! pgrep -r RSD -f "python -m sglang.launch_server" >/dev/null; then
        echo "server process gone after $(( $(date +%s) - t0 ))s"; exit 1; fi
      (( $(date +%s) - t0 > T )) && { echo "timeout"; exit 1; }
      sleep 5
    done ;;
  stop)
    docker exec okc-serve bash -lc 'pkill -INT -f "sglang.launch_server"; sleep 5; pkill -9 -f "sglang.launch_server"; pkill -9 -f "sglang::"; true'
    # An idle MPS server (mps.sh) keeps ~70 MiB; only count sglang processes.
    for i in $(seq 1 60); do
      left=$(pgrep -r RSD -f "^(sglang::|python -m sglang.launch_server)" | wc -l)  # zombies (container init does not reap) excluded
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
      [[ $left -eq 0 && $used -lt 200 ]] && { echo "GPU free of sglang (${used} MiB used)"; exit 0; }
      sleep 2
    done
    echo "GPU still has ${used} MiB in use"; nvidia-smi; exit 1 ;;
  chat)
    PORT=${1:-30000}; MT=${2:-220}
    docker exec okc-serve curl -s -m 600 -w '\nhttp=%{http_code} time=%{time_total}s\n' "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a short Python function that reverses a linked list.\"}],\"max_tokens\":$MT,\"temperature\":0,\"ignore_eos\":true}" \
      | python3 -c "
import sys,json
raw=sys.stdin.read(); body,_,tail=raw.rpartition('\n') if raw.count('\n')>1 else (raw,'','')
try:
    d=json.loads(raw[:raw.rfind('\nhttp=')])
    print('usage', d.get('usage')); print('finish', d['choices'][0].get('finish_reason')); print('text[:120]', repr(d['choices'][0]['message']['content'][:120]))
except Exception as e: print(raw[:2000])
print(raw[raw.rfind('http='):].strip())
" ;;
  mem)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; nvidia-smi --query-gpu=memory.used,memory.total --format=csv ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac
