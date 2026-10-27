cd /work/muse_decode_layer/dev
L16="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED"
echo "== correctness (CPRE combine)"
CASES='d1,v1,d8,d16,d32' REPS=5 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py $L16 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
for fl in "-DM8_NOLOAD" "-DM8_NOLOAD -DM8_NOEARLYBQ" "-DM8_NOLOAD -DM8_NOCPRE" "" "-DM8_NOCPRE"; do
REPS=30 python3 moe8_ph.py /work/muse_decode_layer/sub_v169.py d1e2 $L16 $fl 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
done
