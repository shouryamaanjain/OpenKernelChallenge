#!/bin/bash
# exp39 = exp38 + WR2 / WR4 twins (strips per CTA: half / quarter of the CTAs) of qkv m=16 (576 CTAs) and unpooler m=1 / 8
# (256 CTAs): isolation (one process per candidate), then the full validation if every candidate is clean
cd /work/muse_bf16_proj
F=scratch/runs33/exp39.py
{
for spec in "qkv_gate 16 ('rd', 2, 1, 4, 4, 13511073768459363)" "qkv_gate 16 ('rd', 2, 1, 4, 4, 13511073768461411)" "unpooler 1 ('rd', 1, 2, 8, 4, 13511073772603493)" "unpooler 1 ('rd', 1, 2, 8, 4, 13511073772605541)" "unpooler 8 ('rd', 1, 2, 8, 4, 13511073772603493)" "unpooler 8 ('rd', 1, 2, 8, 4, 13511073772605541)" "qkv_gate 16 ('rd', 2, 1, 4, 4, 13511073768457315)" "unpooler 8 ('rd', 1, 2, 8, 4, 13511073772601445)"; do
  set -- $spec; layer=$1; m=$2; shift 2; cand="$*"
  r=$(flock /work/.gpu.lock timeout 900 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> $r"
done
} > scratch/runs33/iso_exp39.log 2>&1
if ! grep -q -E 'failed|rror' scratch/runs33/iso_exp39.log && [ $(grep -c "OK" scratch/runs33/iso_exp39.log) -ge 8 ]; then
  flock /work/.gpu.lock scratch/runs31/val_v144.sh $F > scratch/runs33/val_exp39.log 2>&1
fi
echo "chain done $(date -u +%T)" > scratch/runs33/chain_exp39.done
