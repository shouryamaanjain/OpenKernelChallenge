#!/usr/bin/env bash
# Reproduce the judge's "+8.4 GB over stock" of the eager-SP diagnostic and its fix (rig-only, TP1).
#   mem_frac_repro.sh [TREE]        default tree: /work/serving/wt-sp
# Three launches of the rank-shaped 5-layer model, 8192-token chunks:
#   A  prefill graphs up to the chunk size (default)      -> post-capture KV sizing
#   B  --cuda-graph-max-bs-prefill 2048                    -> KV pool sized from --mem-fraction-static before capture
#   C  B + a lower --mem-fraction-static (MEM_FRAC_C)      -> pool shrinks by the fraction x GPU memory
# For each: token capacity, free memory at startup, and GPU memory in use after 4 conversations with a
# 20K-token first turn (the allocator keeps its peak reserved, so "used after load" is the peak).
set -uo pipefail
TREE=${1:-/work/serving/wt-sp}
RIG=/home/ubuntu/okc-work/serving/rig
cd $RIG
out() { echo "$@" | tee -a logs/mem-frac-repro.out; }
: > logs/mem-frac-repro.out
run() {
  local name=$1; shift
  ./ctl.sh stop > /dev/null 2>&1
  local log=/work/serving/rig/logs/mem-frac-$name.log
  env "$@" MODEL_SUFFIX=-rank32 LOG=$log nohup ./launch.sh 1 5 $TREE > /dev/null 2>&1 &
  sleep 15
  ./ctl.sh wait 30000 900 > /dev/null || { out "$name: server did not come up"; tail -3 logs/mem-frac-$name.log; return; }
  local start_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 2 --first-tokens 20000 \
    --turn-tokens 800 --max-tokens 64 > logs/mem-frac-$name.load 2>&1
  local peak_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  out "== $name ($*)"
  out "   $(grep -o 'Post-capture KV sizing: KV cache allocated[^│]*' logs/mem-frac-$name.log | head -1 | cut -c1-150)"
  out "   $(grep -o 'max_total_num_tokens=[0-9]*.*available_gpu_mem=[0-9.]* GB' logs/mem-frac-$name.log | head -1 | cut -c1-200)"
  out "   $(grep -o 'Capture target prefill CUDA graph end[^│]*' logs/mem-frac-$name.log | head -1 | cut -c1-150)"
  out "   GPU memory used: after startup ${start_used} MiB, after load ${peak_used} MiB; load: $(tail -1 logs/mem-frac-$name.load | cut -c1-120)"
  ./ctl.sh stop > /dev/null 2>&1
}
run A NO_LOCK=0
run B PREFILL_GRAPH_MAX=2048
run C PREFILL_GRAPH_MAX=2048 MEM_FRAC=${MEM_FRAC_C:-0.73}
out "done $(date -u +%T)"
