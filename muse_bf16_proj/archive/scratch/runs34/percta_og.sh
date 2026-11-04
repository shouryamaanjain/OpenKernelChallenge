#!/bin/bash
# og base vs CH2 at reduced grids (32 / 64 CTAs = the per-CTA regime) and full grid; percta.py takes the GPU lock itself
cd /work/muse_bf16_proj
for c in "('og', 128, 1, 1, 8, 1)" "('og', 128, 1, 1, 4, 1, 16384)" "('og', 128, 1, 1, 3, 1, 16384)"; do
  M=128 timeout 900 python scratch/runs34/percta.py scratch/runs34/exp50.py o 1024 "$c" 2048 4096 8192 2>&1 | grep -E "N=|rror|Traceback"
done
for c in "('og', 256, 1, 1, 5, 1)" "('og', 256, 1, 1, 2, 1, 16384)"; do
  M=256 timeout 900 python scratch/runs34/percta.py scratch/runs34/exp50.py o 1024 "$c" 2048 4096 8192 2>&1 | grep -E "N=|rror|Traceback"
done
echo PERCTA_DONE
