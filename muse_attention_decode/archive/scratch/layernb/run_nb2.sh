#!/bin/bash
# usage: run_nb2.sh <layer file> <tag> [ENV=VAL ...]  (nearby.py takes the GPU lock itself; module names = the file's own)
F="$1"; T="$2"; shift 2
E=""; for kv in "$@"; do E="$E -e $kv"; done
cd /home/ubuntu/okc-work/muse_attention_decode/scratch/layernb
: > nb80_$T.txt; : > nbo_$T.txt
docker exec -e REPS=20 $E okc bash -lc "cd /work/muse_decode_layer && timeout 3600 python3 dev/nearby.py $F '$(cat shapes80.txt)'" >> nb80_$T.txt 2>&1
echo DONE80 >> nb80_$T.txt
docker exec -e REPS=20 $E okc bash -lc "cd /work/muse_decode_layer && timeout 5400 python3 dev/nearby.py $F '$(cat shapes_other.txt)'" >> nbo_$T.txt 2>&1
echo DONEOTHER >> nbo_$T.txt
