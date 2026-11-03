cd /work/muse_moe_w4a16
echo "== resuse v258"; python3 scratch/resuse.py sub_v258.py 2>&1 | grep -E "STACK|error" | tail -3
echo "== hybcheck v258"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v258.py 2>&1 | tail -1
echo "== xlab gc (grid 80)"; XLAB_GRID=80 flock /work/.gpu.lock timeout 900 python3 scratch/run_prepare.py scratch/xlab_gc_local.py 2>&1 | grep -E "^xlab (bs|total|dbg|dbg2)"
