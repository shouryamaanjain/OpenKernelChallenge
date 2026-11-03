#!/bin/bash
cd /work/muse_bf16_proj
F=scratch/runs34/exp44.py
while read -r layer m cand; do
  [ -z "$layer" ] && continue
  r=$(flock /work/.gpu.lock timeout 300 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror|Timeout|skipped" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> ${r:-NO OUTPUT (timeout?)} $(date -u +%T)"
done <<'LIST'
qkv_gate 32 ('wq', 32, 1, 3, 4, 16, 1, 4, 1, 0, 0, 0, 2)
qkv_gate 32 ('wq', 32, 1, 3, 3, 16, 1, 4, 1, 0, 0, 0, 2)
qkv_gate 32 ('wq', 32, 1, 3, 8, 16, 1, 4, 1, 0, 0, 0, 1)
qkv_gate 32 ('wq', 32, 1, 3, 16, 16, 1, 4, 1)
unpooler 32 ('wq', 32, 1, 1, 12, 12, 1, 4, 1)
LIST
echo "iso done $(date -u +%T)"
