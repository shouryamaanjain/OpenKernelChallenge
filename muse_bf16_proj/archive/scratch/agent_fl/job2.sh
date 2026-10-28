#!/bin/bash
# batched GPU job 2 (one flock): x-mode variants vs rd and the pure rings + timelines (H100). arg "buildonly": compile only
cd /work/muse_bf16_proj
B=$1
export FLC='{"qkv_gate": [(16, 1, 1, 4, 0, 12, 0, 2), (16, 1, 1, 4, 2, 12, 0, 2), (16, 1, 1, 4, 1, 12, 0, 2), (16, 1, 1, 4, 3, 12, 0, 2), (16, 1, 1, 4, 5, 12, 0, 2), (16, 1, 2, 2, 2, 12, 0, 2), (16, 1, 2, 2, 3, 12, 0, 2)], "pooler": [(16, 2, 2, 2, 0, 12, 0, 1), (16, 2, 2, 2, 2, 12, 0, 1), (16, 2, 2, 2, 1, 12, 0, 1), (16, 2, 2, 2, 3, 12, 0, 1), (16, 2, 1, 4, 2, 12, 0, 1), (16, 2, 1, 4, 3, 12, 0, 1)], "o": [(16, 4, 1, 4, 1, 12, 0, 1), (16, 4, 1, 4, 3, 12, 0, 1), (16, 4, 1, 4, 0, 12, 0, 1), (16, 4, 1, 4, 2, 12, 0, 1)]}'
export RINGS='{"qkv_gate": [(0, 49152, 2, 16, 144, 4, 1), (0, 24576, 4, 16, 144, 8, 1)], "pooler": [(0, 49152, 2, 16, 128, 8, 1), (0, 24576, 4, 16, 128, 16, 1)], "o": [(0, 24576, 4, 16, 128, 4, 1)]}'
timeout 1500 python scratch/agent_fl/ringref.py $B
timeout 600 python scratch/agent_fl/fl_tl.py pooler 1 16,2,2,2,3,12,0,1 16,2,2,2,2,12,0,1 $B | grep -v "^  iss"
timeout 600 python scratch/agent_fl/fl_tl.py qkv_gate 1 16,1,1,4,3,12,0,2 16,1,1,4,2,12,0,2 $B | grep -v "^  iss"
