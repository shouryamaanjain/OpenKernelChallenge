#!/bin/bash
cd /work/muse_bf16_proj
for r in 1 2; do for t in A B; do
  echo "== $t run $r $(date -u +%T)"
  timeout 1500 python /work/harness/run.py /work/muse_bf16_proj scratch/runs33/pin_o16_$t.py --no-tests --only "decode 16" --reps 60 2>&1 | grep -v -E "^\[tune\]|^\[prep|^\[occ" | grep -E " o |o  |layer|speedup|ratio" | tail -8
done; done
echo "== ctime"
flock /work/.gpu.lock timeout 1200 python3 scratch/pp/ctime.py scratch/runs33/exp38.py o:16 "('rd', 2, 4, 4, 1, 274886299745)" "('rd', 2, 4, 4, 1, 13511073768411233)" 2>&1 | grep -E '^\[[0-9]\]'
echo "done $(date -u +%T)"
