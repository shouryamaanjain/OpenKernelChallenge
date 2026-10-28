#!/bin/bash
# batched GPU job 4 (one flock): blocked k layout (KL 1) vs interleaved, x copy rotation; timelines (H100). "buildonly": compile
cd /work/muse_bf16_proj
B=$1
export FLC='{"qkv_gate": [(16, 1, 1, 4, 0, 12, 0, 2, 0, 1), (16, 1, 1, 4, 1, 12, 0, 2, 0, 1), (16, 1, 1, 4, 0, 12, 0, 2, 0, 0), (16, 1, 2, 2, 0, 12, 0, 2, 0, 1), (16, 1, 2, 2, 1, 12, 0, 2, 0, 1)], "pooler": [(16, 2, 2, 2, 1, 12, 0, 1, 0, 1), (16, 2, 2, 2, 0, 12, 0, 1, 0, 1), (16, 2, 1, 4, 0, 12, 0, 1, 0, 1), (16, 2, 2, 2, 1, 12, 0, 1, 0, 0)], "o": [(16, 4, 1, 4, 1, 12, 0, 1, 0, 1), (16, 4, 1, 4, 0, 12, 0, 1, 0, 1), (16, 4, 1, 4, 1, 12, 0, 1, 0, 0)]}'
export RINGS='{"qkv_gate": [(0, 49152, 2, 16, 144, 4, 1)], "pooler": [(0, 49152, 2, 16, 128, 8, 1)], "o": [(0, 24576, 4, 16, 128, 4, 1)]}'
timeout 1500 python scratch/agent_fl/ringref.py $B
timeout 600 python scratch/agent_fl/fl_tl.py qkv_gate 1 16,1,1,4,0,12,0,2,0,1 16,1,1,4,1,12,0,2,0,1 $B | grep -v "^  iss"
timeout 600 python scratch/agent_fl/fl_tl.py pooler 1 16,2,2,2,1,12,0,1,0,1 $B | grep -v "^  iss"
