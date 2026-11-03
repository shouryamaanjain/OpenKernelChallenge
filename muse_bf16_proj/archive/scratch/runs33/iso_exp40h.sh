#!/bin/bash
# isolation of exp40h's wq head twins + their chunked no-head controls (one process per candidate, 300 s timeout each)
cd /work/muse_bf16_proj
F=scratch/runs33/exp40h.py
for spec in "unpooler 32 ('wq', 32, 1, 1, 3, 16, 1, 4, 1, 0, 0, 0, 2)" "unpooler 32 ('wq', 32, 1, 1, 3, 16, 1, 4, 1, 0, 0, 0, 2, 0, 1)" "qkv_gate 32 ('wq', 32, 1, 3, 4, 16, 1, 4, 1, 0, 0, 0, 2)" "qkv_gate 32 ('wq', 32, 1, 3, 4, 16, 1, 4, 1, 0, 0, 0, 2, 0, 1)" "unpooler 32 ('wq', 32, 1, 1, 12, 16, 1, 4, 1)"; do
  set -- $spec; layer=$1; m=$2; shift 2; cand="$*"
  r=$(flock /work/.gpu.lock timeout 300 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror|Timeout" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> ${r:-NO OUTPUT (timeout?)} $(date -u +%T)"
done
