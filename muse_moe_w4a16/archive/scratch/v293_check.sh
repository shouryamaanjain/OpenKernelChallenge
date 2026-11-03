cd /work/muse_moe_w4a16
for v in v293 v294; do
echo "== hybcheck $v"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck.py sub_$v.py 2>&1 | tail -1
for c in 0 -5; do echo "== freshstress $v case $c"; flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py sub_$v.py $c 300 2>&1 | tail -1; done
echo "== heldout $v"; flock /work/.gpu.lock timeout 1500 python3 scratch/heldout_check.py sub_$v.py 2>&1 | tail -2
done
echo "== all done $(date -u +%H:%M)"
