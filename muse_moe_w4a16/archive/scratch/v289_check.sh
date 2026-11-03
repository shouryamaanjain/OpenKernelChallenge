cd /work/muse_moe_w4a16
echo "== resuse v289 (MAIN)"; flock /work/.gpu.lock python3 scratch/resuse.py sub_v289.py '' 2>&1 | grep -E "STACK|error|Error" | tail -3
echo "== hybcheck v289"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v289.py 2>&1 | tail -1
for c in 0 2 -2 3 4 5 -5; do echo "== freshstress v289 case $c"; flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py sub_v289.py $c 100 2>&1 | tail -1; done
echo "== heldout v289"; flock /work/.gpu.lock timeout 1500 python3 scratch/heldout_check.py sub_v289.py 2>&1 | tail -2
echo "== hybcheck v287"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v287.py 2>&1 | tail -1
echo "== hybcheck v288"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v288.py 2>&1 | tail -1
echo "== all done $(date -u +%H:%M)"
