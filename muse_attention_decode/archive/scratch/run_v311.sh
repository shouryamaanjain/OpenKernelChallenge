#!/bin/bash
cd /work && for v in v311 v312; do echo "== $v tests"; timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_$v.py --no-bench 2>&1 | grep -cE "test PASS"; done
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,7,8,6,7,8 sub_v310.py sub_v311.py sub_v312.py 2>&1 | grep -v Warn | tail -6
echo DONE
