#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab140.py --no-bench > dev/q140.log 2>&1
echo DONE >> dev/q140.log
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_tl350.py --no-bench > dev/qtl350.log 2>&1
echo DONE >> dev/qtl350.log
