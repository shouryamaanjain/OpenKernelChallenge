#!/bin/bash
# H100 TL A/B: v192 vs v198 (bnd5 vectors in registers) at v16 / v32 sliding
cd /home/ubuntu/okc-work/muse_decode_layer
for r in 1 2; do
  for v in 192 198; do
    echo "== tl_$v run $r"
    docker exec -e TL_SHAPES=v16s,v32s okc bash -c "cd /work/muse_decode_layer && timeout 1500 python dev/tl_local.py dev/tl/tl_$v.py 2>&1" | grep -E "^TL|Traceback" | head -10
  done
done
