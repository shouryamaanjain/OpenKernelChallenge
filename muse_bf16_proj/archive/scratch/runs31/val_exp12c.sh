#!/bin/bash
# exp12c full validation + forced-GS nearby shapes (GS candidates only in qkv m=1/8/16 and unpooler m=1/8)
cd /work/muse_bf16_proj
bash scratch/runs31/val_v144.sh scratch/runs31/exp12c.py
echo "== forced-GS nearcheck $(date -u +%T)"; timeout 1200 python scratch/pp/nearcheck.py scratch/runs31/exp12c_forced.py qkv_gate:1 qkv_gate:2 qkv_gate:5 qkv_gate:8 qkv_gate:9 qkv_gate:12 qkv_gate:16 unpooler:1 unpooler:3 unpooler:6 unpooler:8 2>&1 | grep -v Warning | grep -E "FAIL|bad|rror|PASS|ok|max" | tail -16
echo "== done $(date -u +%T)"
