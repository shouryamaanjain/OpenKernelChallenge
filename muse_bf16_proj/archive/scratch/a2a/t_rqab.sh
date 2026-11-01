#!/bin/bash
cd /work/muse_bf16_proj
S=scratch/a2a/sub_rqab.py
timeout 900 python scratch/pp/ctime.py $S router:1 "('rqz1', 16, 4)" "('rqf', 16, 2)" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 900 python scratch/pp/ctime.py $S router:8 "('rqzc', 1, 16, 8, 4, 4096, 1, 3)" "('rqzc', 1, 16, 8, 4, 4608, 1, 3)" "('rqzc', 1, 16, 8, 4, 5120, 1, 3)" "('rqzc', 1, 16, 8, 4, 37376, 1, 3)" "('rrt', 16, 8, 1)" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 900 python scratch/pp/ctime.py $S router:16 "('rrt', 16, 8, 2820)" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 900 python scratch/pp/ctime.py $S router:32 "('rqzc', 4, 16, 8, 8, 2304, 1, 3)" "('rqzc', 4, 16, 8, 8, 2816, 1, 3)" "('rqzc', 4, 16, 8, 8, 3328, 1, 3)" "('rqzc', 4, 16, 8, 8, 35584, 1, 3)" 2>&1 | grep -E "^\[|rror" | tail -2
