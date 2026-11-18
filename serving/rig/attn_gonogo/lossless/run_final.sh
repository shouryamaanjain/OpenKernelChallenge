#!/bin/bash
D=/work/serving/rig/attn_gonogo/lossless
X="docker exec -e TORCH_EXTENSIONS_DIR=/work/serving/rig/attn_gonogo/ext2 -w $D okc"
L=/home/ubuntu/okc-work/serving/rig/attn_gonogo/lossless
date -u
$X python -c "import tierA_lossless as T; print({(b, l): T.plan(b, l == 's') for b in (1,2,3,4,5,6,7,8,10,12,16,20,24,28,32) for l in 'sf'}); print('caps', {(k, c): T._cap(k, c) for k in (0, 1, 2) for c in (1, 2, 3, 4, 6, 8, 12, 16)})" 2>&1 | grep -v -i warn | tee $L/plans_h100.txt
$X timeout 1500 python test_lossless.py --tag test_all_final 2>&1 | grep -v -i warn | tee $L/test_all_final.log
$X timeout 1100 python bench_lossless.py --batches 1,2,3,4,5,8,12,16,24,32 --impls baseline,lossless,lossless_w131k,tierA_old --tag bench_lossless_final 2>&1 | grep -E "^B|Error|Trace" | tee $L/bench_lossless_final.log
date -u
echo RUN_FINAL_DONE
