cd /work/muse_moe_w4a16
echo "== resuse v255"; python3 scratch/resuse.py sub_v255.py 2>&1 | grep STACK | tail -1
echo "== hybcheck v255"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v255.py 2>&1 | tail -1
for c in 4 5 2; do echo "== freshstress v255 case $c"; flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py sub_v255.py $c 100 2>&1 | tail -1; done
echo "== heldout v255"; flock /work/.gpu.lock timeout 1500 python3 scratch/heldout_check.py sub_v255.py 2>&1 | tail -2
