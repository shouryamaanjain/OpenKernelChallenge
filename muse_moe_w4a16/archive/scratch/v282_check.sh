cd /work/muse_moe_w4a16
echo "== resuse v282 (MAIN + W32 build)"; flock /work/.gpu.lock python3 scratch/resuse.py sub_v282.py '' '-DOKC_WGSXR=32,-DOKC_MMAX=32' 2>&1 | grep -E "STACK|error|Error" | tail -3
echo "== hybcheck v282"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v282.py 2>&1 | tail -1
for c in 2 -2 4 5 0; do echo "== freshstress v282 case $c"; flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py sub_v282.py $c 100 2>&1 | tail -1; done
echo "== heldout v282"; flock /work/.gpu.lock timeout 1500 python3 scratch/heldout_check.py sub_v282.py 2>&1 | tail -2
