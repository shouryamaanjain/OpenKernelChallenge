#!/bin/bash
cd /work/muse_moe_w4a16
echo "== resuse dmask"; flock /work/.gpu.lock python3 scratch/resuse.py scratch/v277_dmask.py '' '-DOKC_WGSXR=32,-DOKC_MMAX=32' 2>&1 | grep -E "STACK|error|Error" | tail -3
echo "== hybcheck dmask"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py scratch/v277_dmask.py 2>&1 | tail -1
echo "== judge grid80 $(date -u +%H:%M:%S)"
timeout 2400 python -u tools/judge_local.py --grid 80 --only 32,128,256 --reps 60 --no-base sub_v277.py scratch/v277_dmask.py 2>&1 | tail -8
echo "== judge native $(date -u +%H:%M:%S)"
timeout 2400 python -u tools/judge_local.py --only 32,128,256 --reps 60 --no-base sub_v277.py scratch/v277_dmask.py 2>&1 | tail -8
echo "== done $(date -u +%H:%M:%S)"
