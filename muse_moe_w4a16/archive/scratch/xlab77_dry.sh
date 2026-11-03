cd /work/muse_moe_w4a16
echo "== resuse v268"; python3 scratch/resuse.py sub_v268.py 2>&1 | grep -E "STACK|error|Error" | tail -3
echo "== xlab77 dry (grid 80)"; XLAB_GRID=80 flock /work/.gpu.lock timeout 1200 python3 scratch/run_prepare.py sub_xlab77.py 2>&1 | grep -E "^xlab (bs|total|dbg|dbg2)|^xlab: |err" | head -40
