#!/bin/bash
cd /work/muse_decode_layer
KP_PDIR=/work/muse_attention_decode python3 dev/kprof2.py /work/muse_attention_decode/sub_v467.py 11,9,5,3 12 > dev/qkattn.log 2>&1
echo DONE >> dev/qkattn.log
