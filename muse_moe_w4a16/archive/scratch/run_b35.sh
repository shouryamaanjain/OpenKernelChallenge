#!/bin/bash
cd /work/muse_moe_w4a16
echo "== xlab25 (W cost knobs, local)"; flock /work/.gpu.lock timeout 1500 python tools/labrun.py sub_xlab25.py > scratch/xlab25_local.log 2>&1; grep -E "xlab bs|xlab total|built|Error|Traceback|prepare total|True|False" scratch/xlab25_local.log | cut -c1-300 | head -20
echo "== resuse f0"; timeout 600 python scratch/resuse.py sub_v172f0.py "-DOKC_PRMTSC=1,-DOKC_CSC=1" "-DOKC_PRMTSC=1,-DOKC_CSC=1,-DOKC_WGSA1=136" 2>&1 | grep -E "STACK|error"
echo B35DONE
