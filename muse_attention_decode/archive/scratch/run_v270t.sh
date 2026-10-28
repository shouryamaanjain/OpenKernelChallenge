#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v270t.py 7 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abknob.py 7,7 "sub_v262b.py" "sub_v270t.py" "sub_v270t.py:Q8_B1=(15,4)" "sub_v270t.py:Q8_B1=(33,2)" "sub_v270t.py:Q8_B1=(16,8)" 2>&1 | tail -14
echo DONE
