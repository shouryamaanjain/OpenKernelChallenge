#!/bin/bash
# usage (in container): wqncu.sh out.txt layer m NT NWG CL WS XS DP KQ
out=$1; shift
cd /work/muse_bf16_proj/scratch
python3 wqncu.py "$@" > /dev/null 2>&1   # build the extension outside the lock
flock /work/.gpu.lock /usr/local/cuda/bin/ncu --kernel-name regex:kern --launch-skip 2 --launch-count 1 \
  --section WarpStateStats --section SchedulerStats --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --section SourceCounters --print-details all python3 wqncu.py "$@" > $out 2>&1
