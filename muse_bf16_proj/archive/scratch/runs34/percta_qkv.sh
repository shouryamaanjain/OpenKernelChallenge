#!/bin/bash
cd /work/muse_bf16_proj
P=scratch/runs34/percta.py
for c in "('wq', 32, 1, 3, 16, 16, 1, 4, 1)" "('wq', 32, 1, 3, 4, 16, 1, 4, 1, 0, 0, 0, 2)" "('wq', 32, 1, 3, 3, 16, 1, 4, 1, 0, 0, 0, 2)" "('wq', 32, 1, 3, 8, 16, 1, 4, 1, 0, 0, 0, 1)"; do
  timeout 600 python $P scratch/runs34/exp44.py qkv_gate 8192 "$c" 768 1536 2>&1 | grep -E "^N=|failed"
done
echo "qkv done $(date -u +%T)"
