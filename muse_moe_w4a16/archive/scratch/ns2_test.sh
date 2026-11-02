cd /work/muse_moe_w4a16
echo "== resuse ns2"; python3 scratch/resuse.py sub_v244.py "-DOKC_CSC=1" 2>&1 | tail -1
echo "== hybcheck v244 (NS=NX=2)"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v244.py 2>&1 | tail -1
# judge_local.py takes /work/.gpu.lock itself: no outer flock
echo "== judge_local grid80 (v242k vs v244)"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base --grid 80 scratch/v242_k.py sub_v244.py 2>&1 | tail -3
echo "== judge_local native"; python3 tools/judge_local.py --only 32,128,256 --reps 60 --no-base scratch/v242_k.py sub_v244.py 2>&1 | tail -3
