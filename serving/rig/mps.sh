#!/usr/bin/env bash
# Start/stop a CUDA MPS daemon inside okc-serve so that several TP ranks sharing GPU 0
# run kernels concurrently (without it, ranks are time-sliced and every collective's
# spin-wait costs whole timeslices). launch.sh uses it when RIG_MPS=1.
#   mps.sh start | stop | status
set -uo pipefail
ENVS='export CUDA_MPS_PIPE_DIRECTORY=/tmp/rig-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/rig-mps/log'
case ${1:-status} in
  start)  docker exec okc-serve bash -lc "$ENVS; mkdir -p /tmp/rig-mps/pipe /tmp/rig-mps/log; nvidia-cuda-mps-control -d && echo started" ;;
  stop)   docker exec okc-serve bash -lc "$ENVS; echo quit | nvidia-cuda-mps-control; echo stopped" ;;
  status) docker exec okc-serve bash -lc "$ENVS; pgrep -a nvidia-cuda-mps; tail -5 /tmp/rig-mps/log/control.log 2>/dev/null" ;;
esac
