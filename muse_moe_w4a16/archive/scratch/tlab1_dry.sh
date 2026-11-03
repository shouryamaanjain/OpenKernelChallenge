cd /work/muse_moe_w4a16
echo "== tlab1 dry (grid 80)"; XLAB_GRID=80 flock /work/.gpu.lock timeout 900 python3 scratch/run_prepare.py sub_tlab1.py 2>&1 | grep -E "^tlab|Error|error|Traceback" | head -20
