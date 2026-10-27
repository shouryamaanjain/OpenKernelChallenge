cd /work/muse_decode_layer/dev
L16="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED"
echo "== correctness PFIRST 16 w / DYN=25 / 8 w"
CASES='d1,v1,d8,d16,d32' REPS=8 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py $L16 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
DYN=25 CASES='d1,v1,d8,d16,d32' REPS=5 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py $L16 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
CASES='d1,v1,d8,d16,d32' REPS=5 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== hybrid AMAX=8"
AMAX=8 timeout 900 python3 moeh_test.py /work/muse_decode_layer/sub_v169.py 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas' | tail -7
echo "== phases d1e2: PFIRST NOLOAD / NOPFIRST NOLOAD / PFIRST real / NOPFIRST real"
for fl in "-DM8_NOLOAD" "-DM8_NOLOAD -DM8_NOPFIRST" "" "-DM8_NOPFIRST"; do
REPS=30 python3 moe8_ph.py /work/muse_decode_layer/sub_v169.py d1e2 $L16 $fl 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas' | grep -v "W13(\|W2("
done
echo "== totals NOLOAD: pre_ovh | NOPFIRST | PFIRST"
CASES=d1e2,d1e3,v1e7 ROUNDS=5 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src_pre_ovh|$L16 -DM8_NOLOAD" "moe8_src|$L16 -DM8_NOLOAD -DM8_NOPFIRST" "moe8_src|$L16 -DM8_NOLOAD" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== totals real: pre_ovh | NOPFIRST | PFIRST"
CASES=d1e2,d1e3,v1e7 ROUNDS=5 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src_pre_ovh|$L16" "moe8_src|$L16 -DM8_NOPFIRST" "moe8_src|$L16" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
