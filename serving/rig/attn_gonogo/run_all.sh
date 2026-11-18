#!/bin/bash
# Whole go/no-go run; hold the GPU lock around it from the host:
#   flock /home/ubuntu/okc-work/.gpu.lock bash /home/ubuntu/okc-work/serving/rig/attn_gonogo/run_all.sh
# Kernel-track image (container okc, lmsysorg/sglang:dev-muse-spark-open) for baseline/final/tierA, as the kernel-track
# harness documents; FA3-only cross-check in both okc and okc-serve (judge serving image).
D=/work/serving/rig/attn_gonogo
X="docker exec -e TORCH_EXTENSIONS_DIR=$D/ext -w $D okc"
L=/home/ubuntu/okc-work/serving/rig/attn_gonogo/raw
date -u
nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm,clocks.mem --format=csv,noheader
# 1. smoke: one shape per tierA plan type (lean8s / attn8 C16, attn8 K8 C2 sliding, attn8 full, attn8w full)
$X python err.py --shapes 1s,8s,2f,32f --layouts a --tag err_smoke 2>&1 | tee $L/err_smoke.log
grep -q "FAIL\|Traceback\|Error" $L/err_smoke.log && { echo "SMOKE FAILED"; exit 1; }
# 2. timing, both layouts
$X python bench.py --shapes all --layouts a,b --reps 100 --tag bench_main 2>&1 | tee $L/bench_main.log
# 3. errors, every shape, both layouts
$X python err.py --shapes all --layouts a,b --tag err_all 2>&1 | tee $L/err_all.log
# 4. FA3 alone in both images
$X python fa3only.py --shapes all --layouts a,b --tag fa3_kerneltrack_image 2>&1 | tee $L/fa3_kerneltrack_image.log
docker exec -w $D okc-serve python fa3only.py --shapes all --layouts a,b --tag fa3_serving_image 2>&1 | tee $L/fa3_serving_image.log
date -u
echo RUN_ALL_DONE
