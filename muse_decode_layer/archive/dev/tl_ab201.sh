#!/bin/bash
cd /home/ubuntu/okc-work/muse_decode_layer
for r in 1 2; do
  for v in 200 201; do
    echo "== tl_$v run $r"
    docker exec -e TL_SHAPES=d16s,d32s,d1s,v1s okc bash -c "cd /work/muse_decode_layer && timeout 1500 python dev/tl_local.py dev/tl/tl_$v.py 2>&1" | grep -E "^TL|Traceback" | head -10
  done
done
