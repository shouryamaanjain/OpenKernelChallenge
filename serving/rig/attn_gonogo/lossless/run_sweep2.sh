#!/bin/bash
D=/work/serving/rig/attn_gonogo/lossless
X="docker exec -e TORCH_EXTENSIONS_DIR=/work/serving/rig/attn_gonogo/ext2 -w $D okc"
L=/home/ubuntu/okc-work/serving/rig/attn_gonogo/lossless
$X timeout 600 python plan_sweep.py --batches 1,2,4,6,7,8,10,12 --tag plan_sweep_full 2>&1 | grep -E "^B|Error|Trace" | tee $L/plan_sweep_full.log
$X timeout 600 python plan_sweep.py --layer sliding --batches 3,4,5,6,7,8 --tag plan_sweep_slide 2>&1 | grep -E "^B|Error|Trace" | tee $L/plan_sweep_slide.log
echo SWEEP2_DONE
