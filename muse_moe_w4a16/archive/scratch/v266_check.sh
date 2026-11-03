cd /work/muse_moe_w4a16
echo "== resuse v266"; python3 scratch/resuse.py sub_v266.py 2>&1 | grep -E "STACK|error|Error" | tail -3
echo "== hybcheck v266"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v266.py 2>&1 | tail -1
