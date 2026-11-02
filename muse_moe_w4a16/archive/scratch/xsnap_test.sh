cd /work/muse_moe_w4a16
echo "== resuse xsnap"; python3 scratch/resuse.py sub_v249.py "-DOKC_CSC=1" 2>&1 | tail -1
echo "== hybcheck v249 (XSNAP)"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v249.py 2>&1 | tail -1
# judge_local.py takes /work/.gpu.lock itself: no outer flock
echo "== judge_local grid80 (v248 vs v249)"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base --grid 80 sub_v248.py sub_v249.py 2>&1 | tail -3
echo "== judge_local native"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base sub_v248.py sub_v249.py 2>&1 | tail -3
