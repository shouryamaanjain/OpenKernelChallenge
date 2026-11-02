cd /work/muse_moe_w4a16
echo "== hybcheck v243 (SHPB)"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v243.py 2>&1 | tail -1
# judge_local.py takes /work/.gpu.lock itself: no outer flock
echo "== judge_local grid80 (v239 vs v243)"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base --grid 80 sub_v239.py sub_v243.py 2>&1 | tail -3
echo "== judge_local native"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base sub_v239.py sub_v243.py 2>&1 | tail -3
