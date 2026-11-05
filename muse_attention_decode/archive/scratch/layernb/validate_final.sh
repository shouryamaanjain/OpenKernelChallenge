#!/bin/bash
# usage: validate_final.sh <layer file (abs path)> <tag>   -> renamed copy + 108-shape nearby (80K set first), summaries vs final56
set -e
F="$1"; T="$2"
D=/home/ubuntu/okc-work/muse_attention_decode/scratch/layernb
cp "$F" $D/val_$T.py; md5sum "$F" $D/val_$T.py | tee $D/val_$T.md5
sed -i "s/\"muse_layer_/\"val${T}_muse_layer_/g" $D/val_$T.py
grep -c "\"val${T}_muse_layer_" $D/val_$T.py
: > $D/nb80_$T.txt; : > $D/nbo_$T.txt
docker exec -e REPS=20 okc bash -lc "cd /work/muse_decode_layer && timeout 3600 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/val_$T.py '$(cat $D/shapes80.txt)'" >> $D/nb80_$T.txt 2>&1
echo DONE80 >> $D/nb80_$T.txt
docker exec -e REPS=20 okc bash -lc "cd /work/muse_decode_layer && timeout 5400 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/val_$T.py '$(cat $D/shapes_other.txt)'" >> $D/nbo_$T.txt 2>&1
echo DONEOTHER >> $D/nbo_$T.txt
