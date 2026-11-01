#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/pp/ctime.py scratch/runs31/sub_wqxab.py unpooler:128 "('wqx', 4, 3, 2, 134615040)" "('wqx', 4, 3, 2, 134615296)" "('wqx', 4, 3, 2, 134615048)" "('wqx', 4, 3, 2, 134615304)" 2>&1 | grep -E "^\[[0-9]\]|rror" | tail -4
