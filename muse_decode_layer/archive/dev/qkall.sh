#!/bin/bash
cd /work/muse_decode_layer
python3 dev/kprof.py sub_v375h.py 0,1,2,3,4,5,6,7,8,9,10,11 12 > dev/qkall.log 2>&1
echo DONE >> dev/qkall.log
