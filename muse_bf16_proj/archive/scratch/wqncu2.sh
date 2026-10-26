#!/bin/bash
# usage (in container): wqncu2.sh tag layer m NT NWG CL WS XS DP KQ [ABL] -> /work/muse_bf16_proj/scratch/ncu/tag.{ncu-rep,txt,src.csv}
tag=$1; shift
mkdir -p /work/muse_bf16_proj/scratch/ncu; O=/work/muse_bf16_proj/scratch/ncu/$tag
cd /work/muse_bf16_proj/scratch
python3 wqncu2.py "$@" > /dev/null 2>&1   # build the extension outside the lock
flock /work/.gpu.lock /usr/local/cuda/bin/ncu --kernel-name kern --launch-skip 2 --launch-count 1 --set full \
  --import-source yes -f -o $O python3 wqncu2.py "$@" > $O.log 2>&1
/usr/local/cuda/bin/ncu -i $O.ncu-rep --section WarpStateStats --section SchedulerStats --section SpeedOfLight --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --print-details all > $O.txt 2>&1
/usr/local/cuda/bin/ncu -i $O.ncu-rep --page source --csv --print-source sass > $O.src.csv 2>&1
echo done $O
