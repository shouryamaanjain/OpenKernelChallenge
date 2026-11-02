cd /work/muse_moe_w4a16
echo "== resuse W32 build"; python3 scratch/resuse.py sub_v241.py "-DOKC_CSC=1,-DOKC_WGSXR=32,-DOKC_WGSNS=4,-DOKC_WGSNX=4,-DOKC_MMAX=32" 2>&1 | tail -2
echo "== hybcheck v241"; python3 tools/hybcheck.py sub_v241.py 2>&1 | tail -1
echo "== judge_local grid80 (v239 vs v241) bs32"; python3 tools/judge_local.py --only 32 --reps 80 --no-base --grid 80 sub_v239.py sub_v241.py 2>&1 | tail -3
echo "== judge_local native bs32"; python3 tools/judge_local.py --only 32 --reps 80 --no-base sub_v239.py sub_v241.py 2>&1 | tail -3
