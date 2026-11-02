cd /work/muse_moe_w4a16
# hybcheck / freshstress do not take /work/.gpu.lock themselves: this script runs under an outer flock
for f in sub_c4f.py sub_c3f.py; do echo "== hybcheck $f"; timeout 1500 python3 tools/hybcheck.py $f 2>&1 | tail -1; done
echo "== freshstress c4f d1 400"; timeout 900 python3 tools/freshstress.py sub_c4f.py 0 400 2>&1 | tail -2
echo "== freshstress c3f d1 400"; timeout 900 python3 tools/freshstress.py sub_c3f.py 0 400 2>&1 | tail -2
echo "== freshstress c4f bs256 150"; timeout 900 python3 tools/freshstress.py sub_c4f.py 5 150 2>&1 | tail -2
echo "== freshstress c4f bs32 150"; timeout 900 python3 tools/freshstress.py sub_c4f.py 2 150 2>&1 | tail -2
