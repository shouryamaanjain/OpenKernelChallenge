#!/bin/bash
# validate several candidates in sequence (host side): scratch/valseq.sh v312 v311 v307
cd /home/ubuntu/okc-work/muse_moe_w4a16
for v in "$@"; do docker exec okc bash /work/muse_moe_w4a16/scratch/validate.sh sub_$v.py > scratch/validate_$v.log 2>&1; done
