#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,6,6 sub_v285.py 2>&1 | grep -v Warn | tail -3
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,6,6 sub_v276.py 2>&1 | grep -v Warn | tail -3
flock /work/.gpu.lock timeout 900 python scratch/icache/ic.py 6 sub_v285.py 9 2>&1 | grep -v Warn | tail -1
flock /work/.gpu.lock timeout 900 python scratch/icache/ic.py 6 sub_v276.py 9 2>&1 | grep -v Warn | tail -1
echo DONE
