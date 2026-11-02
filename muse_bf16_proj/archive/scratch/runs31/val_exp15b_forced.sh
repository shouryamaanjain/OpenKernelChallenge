#!/bin/bash
cd /work/muse_bf16_proj
echo "== forced-new nearcheck $(date -u +%T)"; timeout 1500 python scratch/pp/nearcheck.py scratch/runs31/exp15b_forced.py unpooler:9 unpooler:12 unpooler:16 pooler:9 pooler:13 pooler:16 o:9 o:12 o:16 qkv_gate:9 qkv_gate:12 qkv_gate:16 2>&1 | grep -v Warning | grep -E "FAIL|bad|rror" | tail -8
echo "== done $(date -u +%T)"
