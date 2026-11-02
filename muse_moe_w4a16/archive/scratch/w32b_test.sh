cd /work/muse_moe_w4a16
echo "== resuse w32b"; python3 scratch/resuse.py sub_v246.py "-DOKC_CSC=1,-DOKC_WGSXR=32,-DOKC_MMAX=32" 2>&1 | tail -1
echo "== hybcheck v246"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v246.py 2>&1 | tail -1
# judge_local.py takes /work/.gpu.lock itself: no outer flock
echo "== judge_local grid80 bs32 (v242 vs v246)"; python3 tools/judge_local.py --only 32 --reps 80 --no-base --grid 80 sub_v242.py sub_v246.py 2>&1 | tail -3
echo "== judge_local native bs32"; python3 tools/judge_local.py --only 32 --reps 80 --no-base sub_v242.py sub_v246.py 2>&1 | tail -3
