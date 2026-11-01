#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/pp/ctime.py scratch/a2a/sub_veb1.py pooler:128 "('wqxp', 4, 3, 4, 134624768, 2)" "('wqxp', 4, 3, 4, 134616576, 2)" "('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))" 2>&1 | grep -E "^\[|rror" | tail -4
timeout 1500 python scratch/pp/ctime.py scratch/a2a/sub_veb1.py unpooler:128 "('wqxp', 4, 3, 2, 134623232, 0)" "('wqxp', 4, 3, 2, 134615040, 0)" "('wqx', 4, 3, 2, 134615040)" 2>&1 | grep -E "^\[|rror" | tail -4
