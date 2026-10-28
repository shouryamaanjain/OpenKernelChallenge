#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 ncu --cache-control all --clock-control none -k regex:attn --launch-skip 2 --launch-count 1 \
  --section WarpStateStats --section SchedulerStats \
  python scratch/icache/ncu_d1s.py sub_v276.py 0 2>&1 | grep -E "Stall|stall|Warp Cycles|Issued|Eligible|No Instruction|Long Scoreboard|Barrier|Branch|Wait|Membar|Sleeping|Dispatch|Selected|Math|MIO|LG Throttle|Short|Drain|Tex|IMC|Misc|attn" | head -40
echo DONE
