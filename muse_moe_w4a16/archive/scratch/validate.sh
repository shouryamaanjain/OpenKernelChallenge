# usage (host): docker exec okc bash /work/muse_moe_w4a16/scratch/validate.sh sub_vNNN.py > scratch/validate_vNNN.log 2>&1
# resuse (STACK of MAIN + W32), hybcheck 96, freshstress 7 cases x 100, held-out check; each step takes the GPU lock
cd /work/muse_moe_w4a16
f=$1
echo "== resuse $f (MAIN / W32)"; flock /work/.gpu.lock python3 scratch/resuse.py $f '' '-DOKC_WGSXR=32,-DOKC_MMAX=32' 2>&1 | grep -E "STACK|error|Error" | tail -3
echo "== hybcheck $f"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py $f 2>&1 | tail -1
for c in 0 2 -2 3 4 5 -5; do echo "== freshstress $f case $c"; flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py $f $c 100 2>&1 | tail -1; done
echo "== heldout $f"; flock /work/.gpu.lock timeout 1500 python3 scratch/heldout_check.py $f 2>&1 | tail -2
echo "== all done $(date -u +%H:%M)"
