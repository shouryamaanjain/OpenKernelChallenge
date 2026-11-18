#!/bin/bash
# Full lossless validation + timing; hold the GPU lock around it from the host:
#   flock /home/ubuntu/okc-work/.gpu.lock bash /home/ubuntu/okc-work/serving/rig/attn_gonogo/lossless/run_lossless.sh
D=/work/serving/rig/attn_gonogo/lossless
X="docker exec -e TORCH_EXTENSIONS_DIR=/work/serving/rig/attn_gonogo/ext2 -w $D okc"
L=/home/ubuntu/okc-work/serving/rig/attn_gonogo/lossless
date -u
# 1. correctness: every server verify bucket, both layers, + B1 short context (lean8s for B1 sliding)
$X timeout 1500 python test_lossless.py --tag test_all 2>&1 | grep -v -i warn | tee $L/test_all.log
# 2. B1 sliding with attn8 instead of lean8s (the fallback path)
$X timeout 300 python test_lossless.py --batches 1 --layers sliding --no-lean8s --tag test_b1s_attn8 2>&1 | grep -v -i warn | tee $L/test_b1s_attn8.log
date -u
echo RUN_LOSSLESS_DONE
# 3. attribution of the lossless cost (timing-only variants) and lean8s / attn8 for B1 sliding
$X timeout 900 python bench_lossless.py --batches 1,2,4,16,32 --impls lossless,v_norowsum,v_notable,tierA_old --tag bench_attrib 2>&1 | grep -E "^B|Error|Trace" | tee $L/bench_attrib.log
date -u
echo RUN_ATTRIB_DONE
# 4. plan sweep for small-batch full layers (times include the ~4 us graph-replay overhead: compare within a row)
$X timeout 600 python plan_sweep.py --batches 2,3,4,5,6 --tag plan_sweep 2>&1 | grep -E "^B|Error|Trace" | tee $L/plan_sweep.log
date -u
echo RUN_SWEEP_DONE
