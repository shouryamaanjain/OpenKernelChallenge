cd /work/muse_moe_w4a16
echo "== hybcheck v252 (D1_CSC)"; timeout 1500 python3 tools/hybcheck.py sub_v252.py 2>&1 | tail -1
echo "== freshstress d1 300"; timeout 900 python3 tools/freshstress.py sub_v252.py 0 300 2>&1 | tail -1
