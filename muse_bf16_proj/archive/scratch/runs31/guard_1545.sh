#!/bin/bash
# 15:45 UTC guard: if the XPF build of exp2 has not passed its validation (tests 9/9 + candcheck bad 0), restore the
# validated pre-XPF exp2 (diag hook only) so the 16:00:05 launcher never submits an unvalidated file.
cd /home/ubuntu/okc-work/muse_bf16_proj
V=scratch/runs31/exp2x_val.txt
ok=0
if [ "$(grep -c 'test PASS' $V 2>/dev/null)" -ge 9 ] && grep -q "candcheck: bad 0" $V 2>/dev/null; then ok=1; fi
if [ $ok = 1 ]; then echo "$(date -u +%T) exp2 (XPF) validated - keeping it"; else
  cp scratch/runs31/exp2_preslice.py scratch/runs31/exp2.py
  echo "$(date -u +%T) exp2 (XPF) NOT validated - restored exp2_preslice.py (XPF build, validated 13:37)"; fi
