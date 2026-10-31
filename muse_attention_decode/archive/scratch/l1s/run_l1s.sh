#!/bin/bash
# queued lean1s measurements (timelines + A/B timing) under the GPU lock; output -> scratch/l1s/run.log
cd /work/muse_attention_decode
{
for v in "$@"; do
  echo "== timeline $v"
  flock /work/.gpu.lock timeout 300 python3 scratch/l1s/tl_l1s.py sub_${v}t.py 2>&1 | tail -9
done
echo "== abtime"
args=""; for v in "$@"; do args="$args sub_$v.py"; done
flock /work/.gpu.lock timeout 900 python3 scratch/abtime.py 0 sub_v409.py $args sub_v409.py $args 2>&1 | tail -1
echo "== done"
} > scratch/l1s/run.log 2>&1
