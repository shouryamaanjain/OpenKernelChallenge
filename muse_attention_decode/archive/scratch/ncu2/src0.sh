#!/bin/bash
# usage (inside the container, privileged): src.sh impl.py case kernel_regex skip out.csv
# per-SASS-instruction warp stall samples of one kernel_fn launch (after warmup + L2 flush); clocks untouched
cd /work/muse_attention_decode/scratch
timeout 1500 ncu --clock-control none --kernel-name regex:$3 --launch-skip $4 --launch-count 1 --warp-sampling-interval 0 --section SourceCounters \
  --section WarpStateStats --section SpeedOfLight --page source --print-source sass --csv python3 ncu_one.py $1 $2 > $5 2>&1
