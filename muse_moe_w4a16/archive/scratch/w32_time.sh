cd /work/muse_moe_w4a16
# (judge_local.py takes /work/.gpu.lock itself: never wrap it in an outer flock)
echo "== judge_local grid80 (v239 vs v241) bs32"; python3 tools/judge_local.py --only 32 --reps 80 --no-base --grid 80 sub_v239.py sub_v241.py 2>&1 | tail -3
echo "== judge_local native bs32"; python3 tools/judge_local.py --only 32 --reps 80 --no-base sub_v239.py sub_v241.py 2>&1 | tail -3
