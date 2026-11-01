#!/bin/bash
cd /work/muse_bf16_proj
for s in 7 1234 99; do
  echo "== WSEED $s"; WSEED=$s timeout 2400 python scratch/pp/candcheck.py scratch/runs31/sub_v118.py 2>&1 | grep -E "MISMATCH|FAIL|bad|rror|skipped" | tail -12
done
