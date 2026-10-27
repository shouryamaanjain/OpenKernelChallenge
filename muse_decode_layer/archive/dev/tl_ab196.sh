#!/bin/bash
# H100 TL A/B: v192 vs v196 at d1 sliding / full, alternating (each run takes the GPU lock)
cd /home/ubuntu/okc-work/muse_decode_layer
for r in 1 2; do
  for v in 192 196; do
    echo "== tl_$v run $r"
    docker exec -e TL_SHAPES=d1s,d1f okc bash -c "cd /work/muse_decode_layer && timeout 1200 python dev/tl_local.py dev/tl/tl_$v.py 2>&1" | grep -E "^(d1|  )|span|moe|pool|wgemm|bnd|Traceback" | head -40
  done
done
