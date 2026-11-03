cd /work/muse_moe_w4a16
echo "== judge grid 80 (v267t = TIMING ONLY: no post_norm_w, gs from smem)"; timeout 3000 python3 tools/judge_local.py --grid 80 --reps 80 --only 32,128,256 --no-base sub_v263.py scratch/v267t.py 2>&1 | grep -E "A/B|bs="
