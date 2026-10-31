#!/bin/bash
cd /work/muse_moe_w4a16
echo "== emu80 A side + CSC (all shapes)"; timeout 3000 python tools/judge_local.py --no-base --reps 40 --grid 80 sub_v155h.py sub_v172ic.py sub_v161ia.py sub_v172cc.py sub_v174ic.py 2>&1 | grep -E "^ (decode|verify)|A/B|GEOMEAN|geomean" | tail -20
echo "== emu80 W knobs (bs128/256)"; timeout 3000 python tools/judge_local.py --no-base --reps 40 --grid 80 --only 128,256 sub_v172ic.py sub_v172m.py sub_v172x.py sub_v172e.py sub_v172l.py sub_v172mx.py sub_v172mxe.py 2>&1 | grep -E "^ (decode|verify)|A/B" | tail -12
echo B39DONE
