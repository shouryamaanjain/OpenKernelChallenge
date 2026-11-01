#!/bin/bash
# keell0renz public layer vs our v338r on the local judge (sub-only timing, 12 scored shapes)
cd /work/muse_decode_layer
for f in xk_layer.py sub_v338r.py xk_layer.py sub_v338r.py; do
  echo "=== $f $(date -u +%H:%M:%S)"
  python3 dev/run_judge.py /work/muse_decode_layer $f --no-tests --sub-only 2>&1 | grep -vE "^\s*$" | tail -30
done
echo DONE
