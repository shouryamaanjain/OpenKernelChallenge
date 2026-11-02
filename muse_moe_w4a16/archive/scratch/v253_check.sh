cd /work/muse_moe_w4a16
echo "== resuse"; python3 scratch/resuse.py sub_v253.py "-DOKC_CSC=1" 2>&1 | tail -1
echo "== hybcheck v253"; timeout 1500 python3 tools/hybcheck.py sub_v253.py 2>&1 | tail -1
for c in 4 5 2; do echo "== freshstress v253 case $c"; timeout 900 python3 tools/freshstress.py sub_v253.py $c 100 2>&1 | tail -1; done
