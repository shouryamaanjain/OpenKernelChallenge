#!/bin/bash
cd /work/muse_decode_layer
python3 dev/kprof.py sub_v375h.py 10,8 12 > dev/qk10.log 2>&1
echo DONE >> dev/qk10.log
