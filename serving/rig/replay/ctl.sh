#!/usr/bin/env bash
# Helpers around the replay server in okc-real (run on the host).
#   ctl.sh wait [PORT] [TIMEOUT_S]   block until the server answers (or its process is gone)
#   ctl.sh stop [PORT]               kill only the replay server on PORT, wait until its GPU memory is gone
#   ctl.sh log                       tail the newest replay server log
set -uo pipefail
cmd=${1:-}; shift || true
RIG=/home/ubuntu/okc-work/serving/rig/replay
case $cmd in
  wait)
    PORT=${1:-30210}; T=${2:-1800}; t0=$(date +%s)
    while :; do
      if docker exec okc-real curl -sf -m 5 "http://127.0.0.1:$PORT/model_info" >/dev/null 2>&1; then
        echo "ready after $(( $(date +%s) - t0 ))s"; exit 0; fi
      if (( $(date +%s) - t0 > 20 )) && ! docker exec okc-real pgrep -f "launch_server.*--port $PORT" >/dev/null; then
        echo "server process gone after $(( $(date +%s) - t0 ))s"; exit 1; fi
      (( $(date +%s) - t0 > T )) && { echo "timeout"; exit 1; }
      sleep 5
    done ;;
  stop)
    PORT=${1:-30210}
    pids=$(docker exec okc-real pgrep -f "launch_server.*--port $PORT" | tr '\n' ' ')
    [[ -z $pids ]] && { echo "no replay server on port $PORT"; }
    # children (scheduler / detokenizer) of the launch_server process
    kids=""
    for p in $pids; do kids="$kids $(docker exec okc-real pgrep -P $p | tr '\n' ' ')"; done
    [[ -n $pids ]] && docker exec okc-real kill -INT $pids 2>/dev/null
    sleep 8
    for p in $pids $kids; do docker exec okc-real kill -9 $p 2>/dev/null; done
    for i in $(seq 1 45); do
      left=$(docker exec okc-real pgrep -f "launch_server.*--port $PORT" | wc -l)
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
      [[ $left -eq 0 && $used -lt 1000 ]] && { echo "replay server gone, GPU ${used} MiB used"; exit 0; }
      sleep 2
    done
    echo "after stop: ${left} replay processes, GPU ${used} MiB used"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; exit 1 ;;
  log)
    ls -t $RIG/logs/server-*.log | head -1 | xargs tail -n ${1:-40} ;;
  *) sed -n 2,5p "$0"; exit 2 ;;
esac
