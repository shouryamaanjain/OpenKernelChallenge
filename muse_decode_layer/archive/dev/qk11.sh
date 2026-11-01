#!/bin/bash
cd /work/muse_decode_layer
python3 dev/kprof.py sub_v375h.py 11,9,5,3 12 > dev/qk11.log 2>&1
echo DONE >> dev/qk11.log
