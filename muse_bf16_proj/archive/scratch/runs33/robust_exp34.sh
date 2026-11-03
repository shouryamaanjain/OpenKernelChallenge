#!/bin/bash
# broader robustness pass on exp34 (superset of tonight's candidates): held-out weight seeds + more nearby shapes
cd /work/muse_bf16_proj
F=scratch/runs33/exp34.py
for s in 12345 777; do echo "== candcheck WSEED=$s"; WSEED=$s timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8; done
echo "== nearcheck wide"
timeout 1500 python scratch/pp/nearcheck.py $F qkv_gate:3 qkv_gate:9 qkv_gate:20 qkv_gate:31 qkv_gate:40 qkv_gate:96 qkv_gate:200 o:2 o:9 o:17 o:31 o:47 o:100 pooler:2 pooler:12 pooler:24 pooler:33 pooler:64 pooler:129 pooler:250 unpooler:2 unpooler:9 unpooler:17 unpooler:31 unpooler:64 unpooler:127 unpooler:200 router:2 router:16 router:31 router:64 router:200 2>&1 | grep -E "FAIL|bad|rror" | tail -12
echo "done $(date -u +%T)"
