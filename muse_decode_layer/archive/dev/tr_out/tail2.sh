cd /work/muse_decode_layer/dev
L16="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED"
echo "== correctness (old start + TAIL): 16 w / SLICES=8 / DYN=25 / 8 w / hybrid"
CASES='d1,v1,d8,d16,d32' REPS=6 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py $L16 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
SLICES=8 CASES='d1,v1,d8,d16,d32' REPS=4 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py $L16 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
DYN=25 CASES='d1,v1,d8,d16,d32' REPS=4 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py $L16 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
CASES='d1,v1,d8,d16,d32' REPS=4 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
AMAX=8 python3 moeh_test.py /work/muse_decode_layer/sub_v169.py 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas' | tail -6
echo "== phases d1e2: TAIL NOLOAD / NOTAIL NOLOAD / TAIL real / NOTAIL real / NOHALF real"
for fl in "-DM8_NOLOAD" "-DM8_NOLOAD -DM8_NOTAIL" "" "-DM8_NOTAIL" "-DM8_NOHALF"; do
REPS=30 python3 moe8_ph.py /work/muse_decode_layer/sub_v169.py d1e2 $L16 $fl 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas' | grep "event\|first stage\|W2(1) end\|loop end\|exit\|moe8c after\|moe8c end"
done
echo "== totals NOLOAD: NOTAIL | TAIL | TAIL NOHALF | TAIL + sliced combine 8"
CASES=d1e2,d1e3,v1e7,v1e5 ROUNDS=8 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16 -DM8_NOLOAD -DM8_NOTAIL" "moe8_src|$L16 -DM8_NOLOAD" "moe8_src|$L16 -DM8_NOLOAD -DM8_NOHALF" "moe8_src|$L16 -DM8_NOLOAD SLICES=8" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== totals real: NOTAIL | TAIL | TAIL NOHALF | TAIL + sliced combine 8"
CASES=d1e2,d1e3,v1e7,v1e5 ROUNDS=8 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16 -DM8_NOTAIL" "moe8_src|$L16" "moe8_src|$L16 -DM8_NOHALF" "moe8_src|$L16 SLICES=8" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
