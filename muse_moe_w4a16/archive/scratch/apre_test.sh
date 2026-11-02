cd /work/muse_moe_w4a16
echo "== hybcheck v238"; python3 tools/hybcheck.py sub_v238.py 2>&1 | tail -2
echo "== judge_local native bs8 (v237 vs v238)"; python3 tools/judge_local.py --only 8 --reps 80 --no-base sub_v237.py sub_v238.py 2>&1 | tail -6
echo "== judge_local grid80 bs8"; python3 tools/judge_local.py --only 8 --reps 80 --no-base --grid 80 sub_v237.py sub_v238.py 2>&1 | tail -6
