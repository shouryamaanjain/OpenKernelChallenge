#!/bin/bash
# usage (inside the container, privileged): src_pool.sh impl.py case kernel_regex skip pool out.csv   (pool 0 = real page table)
cd /work/muse_attention_decode/scratch/ncu2
timeout 1500 ncu --clock-control none --kernel-name regex:$3 --launch-skip $4 --launch-count 1 --section SourceCounters \
  --section WarpStateStats --section SpeedOfLight --page source --print-source sass --csv python3 ncu_pool.py $1 $2 $5 > $6 2>&1
