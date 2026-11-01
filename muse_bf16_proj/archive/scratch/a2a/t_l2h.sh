#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/a2a/tl.py scratch/a2a/sub_l2h.py unpooler:128 "('wqxp', 4, 3, 2, 134615040, 0)" "('wqxp', 4, 3, 2, 134615072, 0)" "('wqxp', 4, 3, 2, 201723904, 0)" 2>&1 | grep -E '^TL|rror' | tail -4
timeout 1500 python scratch/a2a/tl.py scratch/a2a/sub_l2h.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616608, 2)" 2>&1 | grep -E '^TL|rror' | tail -3
timeout 1500 python scratch/pp/ctime.py scratch/a2a/sub_l2h.py unpooler:128 "('wqxp', 4, 3, 2, 134615040, 0)" "('wqxp', 4, 3, 2, 134615072, 0)" 2>&1 | grep -E "^\[|rror" | tail -2
