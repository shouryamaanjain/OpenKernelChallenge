cd /work/muse_moe_w4a16
for c in 4 5 2; do echo "== freshstress v248 case $c"; timeout 900 python3 tools/freshstress.py sub_v248.py $c 120 2>&1 | tail -1; done
