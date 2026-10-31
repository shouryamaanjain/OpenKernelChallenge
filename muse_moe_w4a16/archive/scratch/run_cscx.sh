#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q CSCLDONE scratch/run_cscl.log 2>/dev/null; do sleep 10; done
echo "== hybcheck v161ih (CSCL A + CSCX W)"; timeout 900 python tools/hybcheck_l.py sub_v161ih.py 2>&1 | tail -4
echo "== xbuild res"; python tools/xbuild.py sub_v161ih.py "" 2>&1 | tail -2
echo CSCXDONE
