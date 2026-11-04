#!/bin/bash
# nearby decode-16 sliding contexts for the layer's FXS 4 (final52) vs A7; nearby.py takes the GPU lock itself (no flock here)
cd /home/ubuntu/okc-work/muse_attention_decode/scratch/layerfx
S="16:sliding:1:2000,16:sliding:1:20000,16:sliding:1:40000,16:sliding:1:120000,16:sliding:1:300000"
: > nearby_fx.txt
for v in 4 0; do
  echo "=== MUSE_A_FXS=$v" >> nearby_fx.txt
  docker exec -e MUSE_A_FXS=$v -e REPS=30 okc bash -lc "cd /work/muse_decode_layer && timeout 2400 python3 dev/nearby.py /work/muse_decode_layer/sub_final52.py '$S'" >> nearby_fx.txt 2>&1
done
echo ALLDONE >> nearby_fx.txt
