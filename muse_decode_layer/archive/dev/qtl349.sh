#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/q140.log 2>/dev/null; do sleep 15; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_tl349.py --no-bench > dev/qtl349.log 2>&1
echo DONE >> dev/qtl349.log
