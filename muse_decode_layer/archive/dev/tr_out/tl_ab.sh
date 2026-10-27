cd /work/muse_decode_layer
for r in 1 2; do
for v in A B; do
echo "== run $r $v"
TL_SHAPES=d1s,d1f,v1s MUSE_MOE8_MAXT=8 python3 dev/tl_local.py dev/tl/tl_m8$v.py 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
done
done
