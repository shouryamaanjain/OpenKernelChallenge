#!/usr/bin/env bash
# What does CUDA_MODULE_LOADING=EAGER cost at startup? (rig-only) Same tree and flags, default (lazy) vs eager kernel
# loading: time to ready, GPU memory per rank process at ready, total used. Lazy loading (the default since CUDA 12.2)
# loads a kernel at its first launch and can deadlock when that launch must run beside a kernel that waits for it or
# for another rank (CUDA programming guide, "Lazy loading"; an open SGLang issue reports all schedulers stuck in
# cuModuleLoadData under the 300 s watchdog: the symptom of our Nov 16 scored run).
#   eager_loading_probe.sh TREE [FLAGS...]      env TP (4) MODEL (-e128h64) KV (130000)
set -uo pipefail
T=$1; shift
cd /home/ubuntu/okc-work/serving/rig
for mode in lazy eager; do
  ./ctl.sh stop > /dev/null 2>&1
  env=""; [[ $mode == eager ]] && env="CUDA_MODULE_LOADING=EAGER"
  N=eagerprobe-$(basename $T)-$mode; mkdir -p logs/$N
  t0=$(date +%s)
  MODEL_SUFFIX=${MODEL:--e128h64} CHUNKED_PREFILL=16384 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=${KV:-130000} \
    LOG=/work/serving/rig/logs/$N/server.log EXTRA_ENV="$env" \
    nohup ./launch.sh ${TP:-4} 5 $T --enable-layernorm-sp --min-free-slots-delay 12 --cuda-graph-max-bs-decode 8 "$@" > /dev/null 2>&1 &
  sleep 30
  ./ctl.sh wait 30000 1500 > /dev/null || { echo "$mode: launch failed: $(grep -m2 'Error' logs/$N/server.log | cut -c1-200)"; continue; }
  ready=$(( $(date +%s) - t0 ))
  per=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' ')
  tot=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  kv=$(grep -o "max_total_num_tokens=[0-9]*" logs/$N/server.log | tail -1)
  echo "$mode: ready after ${ready}s | per-process MiB: $per| total used $tot MiB | $kv | env in log: $(grep -c 'CUDA_MODULE_LOADING' logs/$N/server.log)"
done
./ctl.sh stop > /dev/null 2>&1
echo "EAGER PROBE done $(date -u +%T)"
