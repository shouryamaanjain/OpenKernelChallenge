#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab141.py --no-bench > dev/q141.log 2>&1
echo DONE >> dev/q141.log
