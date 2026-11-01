#!/bin/bash
cd /work/muse_bf16_proj
echo "== candcheck $(date -u +%T)"; ONLY=o,unpooler,pooler,qkv_gate timeout 2400 python scratch/pp/candcheck.py scratch/a2a/sub_vpxnew.py 2>&1 | grep -E "MISMATCH|FAIL|bad|rror|skipped" | tail -5
for v in old new; do
 timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_vpx$v.py o:1 "('rd', 1, 2, 8, 1, 274890490085)" "('rd', 1, 2, 8, 1, 8388837)" 2>&1 | grep -E "^\[|rror" | tail -2 | sed "s/^/$v o1 /"
 timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_vpx$v.py o:8 "('rd', 1, 2, 8, 1, 274890490085)" "('rd', 1, 2, 8, 1, 8388837)" 2>&1 | grep -E "^\[|rror" | tail -2 | sed "s/^/$v o8 /"
 timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_vpx$v.py unpooler:1 "('rd', 1, 2, 8, 4, 274890489957)" "('rd', 1, 2, 8, 4, 8388709)" 2>&1 | grep -E "^\[|rror" | tail -2 | sed "s/^/$v u1 /"
 timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_vpx$v.py unpooler:8 "('rd', 1, 2, 8, 4, 274890489957)" "('rd', 1, 2, 8, 4, 8388709)" 2>&1 | grep -E "^\[|rror" | tail -2 | sed "s/^/$v u8 /"
 timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_vpx$v.py qkv_gate:1 "('rd', 1, 1, 16, 1, 274890489973)" "('rd', 1, 1, 16, 1, 137447342197)" 2>&1 | grep -E "^\[|rror" | tail -2 | sed "s/^/$v q1 /"
 timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_vpx$v.py pooler:8 "('rd', 1, 1, 16, 1, 274890492133)" "('rd', 1, 1, 16, 1, 274886297829)" 2>&1 | grep -E "^\[|rror" | tail -2 | sed "s/^/$v p8 /"
done
echo "all done $(date -u +%T)"
