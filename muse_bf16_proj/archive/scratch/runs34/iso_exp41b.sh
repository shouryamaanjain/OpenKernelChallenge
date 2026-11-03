#!/bin/bash
# isolation of exp41's new instantiations (deeper base rings, 10-warp LW, o m=32 base mq)
cd /work/muse_bf16_proj
F=scratch/runs34/exp41.py
while read -r layer m cand; do
  [ -z "$layer" ] && continue
  r=$(flock /work/.gpu.lock timeout 300 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror|Timeout" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> ${r:-NO OUTPUT (timeout?)} $(date -u +%T)"
done <<'LIST'
qkv_gate 32 ('mq', 4, 2, 4, 2, 8, 1, 256, 3)
unpooler 32 ('mq', 4, 2, 4, 2, 8, 1, 256)
pooler 32 ('mq', 4, 1, 8, 2, 12, 1, 256)
pooler 32 ('mq', 4, 1, 10, 2, 10, 1, 16640)
o 32 ('mq', 4, 2, 4, 2, 4, 1, 256)
LIST
echo "iso done $(date -u +%T)"
