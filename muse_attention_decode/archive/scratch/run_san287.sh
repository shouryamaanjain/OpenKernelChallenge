#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 compute-sanitizer --tool memcheck --print-limit 5 python scratch/vtest.py sub_v287.py 3 2>&1 | grep -v Warn | grep -E "Invalid|at |by thread|Address|ERROR|PASS|FAIL|out of bounds|shared|global" | head -30
echo DONE
