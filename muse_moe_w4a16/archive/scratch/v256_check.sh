cd /work/muse_moe_w4a16
echo "== hybcheck v256"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_v256.py 2>&1 | tail -1
echo "== freshstress v256 case 4"; flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py sub_v256.py 4 150 2>&1 | tail -1
