#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/pp/onecand.py scratch/a2a/sub_pl1.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" 2>&1 | grep -E "ONECAND|rror" | tail -3
timeout 1500 python scratch/pp/onecand.py scratch/a2a/sub_pl1.py pooler:100 "('wqxp', 4, 3, 4, 134616576, 1)" 2>&1 | grep -E "ONECAND|rror" | tail -3
for r in 1 2; do timeout 1500 python scratch/pp/tunelog.py scratch/a2a/sub_pl1.py pooler:128 2>&1 | grep -E "\[tune\]|rror" | cut -c1-500; done
