#!/bin/bash
cd /work/muse_bf16_proj
S=scratch/runs31/sub_v118u.py
timeout 900 python scratch/pp/ctime.py $S qkv_gate:256 "('lt', 0, (66, 124, 1, 0, 0, 0, 35, 0, 2))" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 900 python scratch/pp/ctime.py $S o:256 "('og', 256, 1, 1, 5, 1)" "('lt', 1, (66, 21, 1, 0, 0, 4, 35, 0, 2))" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 900 python scratch/pp/ctime.py $S pooler:256 "('lt', 1, (66, 18, 1, 0, 0, 0, 35, 0, 2))" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 900 python scratch/pp/ctime.py $S unpooler:256 "('lt', 1, (66, 20, 1, 0, 0, 0, 35, 0, 2))" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 900 python scratch/pp/ctime.py $S router:256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 641)" "('rtz', 2, 8, 6, 2, 3, 1, 0, 128)" 2>&1 | grep -E "^\[|rror" | tail -2
