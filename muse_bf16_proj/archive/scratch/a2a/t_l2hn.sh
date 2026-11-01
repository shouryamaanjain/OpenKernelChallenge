#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/a2a/tl.py scratch/a2a/sub_l2hn.py unpooler:128 "('wqxp', 4, 3, 2, 134615040, 0)" "('wqxp', 4, 3, 2, 134623232, 0)" "('wqxp', 4, 3, 2, 201723904, 0)" 2>&1 | grep -E '^TL|rror' | tail -4
