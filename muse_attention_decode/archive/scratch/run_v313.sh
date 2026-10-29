#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v313.py 9,11,9 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/l2proxy.py 9,11 150000 sub_v310.py sub_v313.py 2>&1 | grep -v Warn | tail -2
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 9,11,9,11 sub_v310.py sub_v313.py 2>&1 | grep -v Warn | tail -4
cd /work && timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v313.py --no-bench 2>&1 | grep -cE "test PASS"
echo DONE
