#!/bin/bash
# 108-shape nearby on final62f via val_f62f.py (= final62e with valf62d_ module names; Python-only diff to 62d -> no rebuild)
D=/home/ubuntu/okc-work/muse_attention_decode/scratch/layernb; T=f62f
: > $D/nb80_$T.txt; : > $D/nbo_$T.txt
docker exec -e REPS=20 okc bash -lc "cd /work/muse_decode_layer && timeout 3600 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/val_$T.py '$(cat $D/shapes80.txt)'" >> $D/nb80_$T.txt 2>&1
echo DONE80 >> $D/nb80_$T.txt
docker exec -e REPS=20 okc bash -lc "cd /work/muse_decode_layer && timeout 5400 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/val_$T.py '$(cat $D/shapes_other.txt)'" >> $D/nbo_$T.txt 2>&1
echo DONEOTHER >> $D/nbo_$T.txt
