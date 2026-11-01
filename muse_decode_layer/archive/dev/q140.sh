#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/q349b_kprof.log 2>/dev/null; do sleep 15; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab140.py --no-bench > dev/q140.log 2>&1
echo DONE >> dev/q140.log
