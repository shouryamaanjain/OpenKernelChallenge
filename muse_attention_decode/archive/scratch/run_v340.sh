#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 3,5,3,5,3,5 sub_v340off.py sub_v340.py sub_v340f45.py sub_v340off.py 2>&1 | grep -v Warn | tail -6
echo DONE
