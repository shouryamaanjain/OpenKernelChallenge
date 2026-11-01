#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/q347t.log 2>/dev/null; do sleep 10; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab138.py --no-bench > dev/q138.log 2>&1
echo DONE >> dev/q138.log
