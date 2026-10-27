cd /work/muse_decode_layer/dev
L16="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED"
for c in d1e2 v1e7; do
REPS=30 python3 moe8_ph.py /work/muse_decode_layer/sub_v169.py $c $L16 -DM8_NOLOAD 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
REPS=30 python3 moe8_ph.py /work/muse_decode_layer/sub_v169.py $c $L16 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
done
