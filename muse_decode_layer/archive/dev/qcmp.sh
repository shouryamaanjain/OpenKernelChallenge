#!/bin/bash
# local judge: final5 (board candidate since Oct 31) vs final6 (v355), 2 rounds, sub-only timing
cd /work/muse_decode_layer
for f in sub_final5.py sub_final6.py sub_final5.py sub_final6.py; do
  echo "=== $f $(date -u +%H:%M:%S)"
  python3 dev/run_judge.py /work/muse_decode_layer $f --no-tests --sub-only 2>&1 | grep -E "^load|submission  " | cut -c1-200
done > dev/qcmp.log 2>&1
echo DONE >> dev/qcmp.log
