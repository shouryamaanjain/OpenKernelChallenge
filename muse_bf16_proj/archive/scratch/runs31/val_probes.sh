#!/bin/bash
cd /work/muse_bf16_proj
for f in probe_mqdiag probe_smtl; do
  echo "== $f"; timeout 1800 python /work/harness/run.py /work/muse_bf16_proj scratch/runs31/$f.py --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|\[diag\]|\[smtl\]" | cut -c1-300 | tail -16
done
