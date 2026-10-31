#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q ALLDONE scratch/run_csc1.log 2>/dev/null; do sleep 10; done
echo "== hybcheck v160eh (EARLYW=1)"; python tools/hybcheck_l.py sub_v160eh.py 2>&1 | tail -4
for f in sub_v160mh.py sub_v160eh.py; do for c in 5 4; do echo "== freshstress $f case $c"; flock /work/.gpu.lock python tools/freshstress.py $f $c 100 2>&1 | tail -2; done; done
echo "== freshstress sub_v159ih.py cases 0-3"; for c in 0 1 2 3; do flock /work/.gpu.lock python tools/freshstress.py sub_v159ih.py $c 60 2>&1 | tail -1; done
echo "== lab xlab14"; flock /work/.gpu.lock python tools/labrun.py sub_xlab14.py 2>&1 | grep -E "xlab|prepare total|True|False|Error|Traceback" | head -40
echo "== lab xlab15"; flock /work/.gpu.lock python tools/labrun.py sub_xlab15.py 2>&1 | grep -E "xlab|prepare total|True|False|Error|Traceback" | head -40
echo "== lab143"; flock /work/.gpu.lock python tools/labrun.py sub_lab143.py 2>&1 | tail -60
echo B2DONE
