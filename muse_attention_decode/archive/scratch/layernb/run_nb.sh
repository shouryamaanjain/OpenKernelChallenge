#!/bin/bash
# nearby.py on the decode-layer session's final candidate (their file, their module names; nearby.py takes the GPU lock itself)
cd /home/ubuntu/okc-work/muse_attention_decode/scratch/layernb
: > nb80.txt; : > nb_other.txt
docker exec -e REPS=20 okc bash -lc "cd /work/muse_decode_layer && timeout 3600 python3 dev/nearby.py /work/muse_decode_layer/sub_final54.py '$(cat shapes80.txt)'" >> nb80.txt 2>&1
echo DONE80 >> nb80.txt
docker exec -e REPS=20 okc bash -lc "cd /work/muse_decode_layer && timeout 5400 python3 dev/nearby.py /work/muse_decode_layer/sub_final54.py '$(cat shapes_other.txt)'" >> nb_other.txt 2>&1
echo DONEOTHER >> nb_other.txt
