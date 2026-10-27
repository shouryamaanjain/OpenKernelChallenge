#!/bin/bash
# usage: ncu_src.sh impl case kernel_regex out.csv -> per-SASS-instruction stall samples
cd /work/muse_attention_decode/scratch
timeout 1500 ncu --kernel-name regex:$3 --launch-skip 2 --launch-count 1 --section SourceCounters --page source --print-source sass --csv python ncu_one.py $1 $2 > $4 2>&1
