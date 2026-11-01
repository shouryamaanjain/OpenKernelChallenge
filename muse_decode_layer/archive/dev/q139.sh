#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/q348_seeds.log 2>/dev/null; do sleep 15; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab139.py --no-bench > dev/q139.log 2>&1
echo DONE >> dev/q139.log
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_tl348.py --no-bench > dev/qtl348.log 2>&1
echo DONE >> dev/qtl348.log
