#!/bin/bash
cd /work/muse_bf16_proj
P=scratch/runs34/percta.py
for c in "('wq', 32, 1, 3, 16, 16, 1, 4, 1)" "('wq', 32, 1, 3, 15, 15, 1, 5, 1)" "('wq', 32, 1, 3, 20, 10, 1, 5, 1)" "('wq', 32, 1, 3, 18, 12, 1, 6, 1)" "('wq', 32, 1, 3, 12, 12, 1, 6, 1)" "('wq', 32, 1, 3, 14, 14, 1, 7, 1)"; do
  timeout 600 python $P scratch/runs34/exp45.py qkv_gate 8192 "$c" 768 1536 2>&1 | grep -E "^N=|failed|rror" | sed 's/(graph - trivial, cold) | //; s/ past a 1.3 us start//' | cut -c1-190
done
echo "kq done $(date -u +%T)"
