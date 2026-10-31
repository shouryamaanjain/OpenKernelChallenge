#!/bin/bash
# per-kernel profiles of the public alygg77 layer and ours on d32 s, v16 s/f, v32 s/f (one prepare each)
cd /work/muse_decode_layer
python dev/prof_multi.py dev/ext/aly_layer.py 4,8,9,10,11 20 > dev/prof_aly.log 2>&1
python dev/prof_multi.py sub_v292r.py 4,8,9,10,11 20 > dev/prof_v292r.log 2>&1
echo PAIR DONE
