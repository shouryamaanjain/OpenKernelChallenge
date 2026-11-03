#!/bin/bash
cd /work/muse_moe_w4a16
echo "== resuse ax2"; flock /work/.gpu.lock python3 scratch/resuse.py scratch/v296_ax2c.py '' '-DOKC_WGSXR=32,-DOKC_MMAX=32' 2>&1 | grep -E "STACK|error|Error" | tail -3
echo "== hybcheck ax2"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py scratch/v296_ax2c.py 2>&1 | tail -1
for c in 2 4 5 -2 -3; do echo "== freshstress ax2 case $c"; flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py scratch/v296_ax2c.py $c 60 2>&1 | tail -1; done
echo "== judge grid80 $(date -u +%H:%M:%S)"
timeout 2400 python -u tools/judge_local.py --grid 80 --only 32,128,256 --reps 60 --no-base sub_v296.py scratch/v296_ax2c.py 2>&1 | tail -4
echo "== done $(date -u +%H:%M:%S)"
