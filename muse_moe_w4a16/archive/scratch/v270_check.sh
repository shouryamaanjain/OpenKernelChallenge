cd /work/muse_moe_w4a16
echo "== resuse v270"; python3 scratch/resuse.py sub_v270.py 2>&1 | grep -E "STACK|error|Error" | tail -3
echo "== hybcheck v270"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v270.py 2>&1 | tail -1
for c in 2 4 5 0; do echo "== freshstress v270 case $c"; flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py sub_v270.py $c 100 2>&1 | tail -1; done
echo "== heldout v270"; flock /work/.gpu.lock timeout 1500 python3 scratch/heldout_check.py sub_v270.py 2>&1 | tail -2
