cd /work/muse_moe_w4a16
for v in v264 v265; do echo "== resuse $v"; python3 scratch/resuse.py sub_$v.py 2>&1 | grep -E "STACK|error|Error" | tail -3; done
echo "== hybcheck v264"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v264.py 2>&1 | tail -1
for c in 2 4 5; do echo "== freshstress v264 case $c"; flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py sub_v264.py $c 100 2>&1 | tail -1; done
echo "== judge grid 80"; timeout 3000 python3 tools/judge_local.py --grid 80 --reps 80 --only 32,128,256 --no-base sub_v263.py sub_v264.py sub_v265.py 2>&1 | grep -E "A/B|bs="
