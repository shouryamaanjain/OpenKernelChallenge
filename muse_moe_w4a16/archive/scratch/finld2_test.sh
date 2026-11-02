cd /work/muse_moe_w4a16
echo "== hybcheck v240f (fixed)"; python3 tools/hybcheck.py sub_v240f.py 2>&1 | tail -1
echo "== judge_local grid80 (v239 vs v240f)"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base --grid 80 sub_v239.py sub_v240f.py 2>&1 | tail -3
echo "== judge_local native"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base sub_v239.py sub_v240f.py 2>&1 | tail -3
