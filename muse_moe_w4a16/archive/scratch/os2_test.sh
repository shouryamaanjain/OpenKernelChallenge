cd /work/muse_moe_w4a16
echo "== hybcheck os2"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py scratch/v248_os2.py 2>&1 | tail -1
echo "== judge grid 80"; timeout 3000 python3 tools/judge_local.py --grid 80 --reps 80 --only 32,128,256 --no-base sub_v248.py scratch/v248_os2.py 2>&1 | grep -E "A/B|bs=" 
echo "== judge native"; timeout 3000 python3 tools/judge_local.py --reps 80 --only 32,128,256 --no-base sub_v248.py scratch/v248_os2.py 2>&1 | grep -E "A/B|bs="
