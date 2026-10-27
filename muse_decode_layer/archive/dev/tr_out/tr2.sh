cd /work/muse_decode_layer/dev
L16="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED -DM8_NOLOAD"
FINE=1 python3 moe8_tr.py /work/muse_decode_layer/sub_v169.py $L16 -DM8_TRW=0 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas' > tr_out/n16_w0.txt
FINE=1 python3 moe8_tr.py /work/muse_decode_layer/sub_v169.py $L16 -DM8_TRW=17 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas' > tr_out/n16_w17.txt
echo "== NORED / NORED2"
CASES=d1e2,v1e7 ROUNDS=3 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16" "moe8_src|$L16 -DM8_NORED2" "moe8_src|$L16 -DM8_NORED" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== HOIST"
CASES=d1e2,d1e3,v1e7 ROUNDS=5 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16" "moe8_src|$L16 -DM8_HOIST" "moe8_src|-DM8_NOLOAD" "moe8_src|-DM8_NOLOAD -DM8_HOIST" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== BULKRED correctness"
CASES='d1,v1,d8,d16,d32' REPS=10 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py -DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED -DM8_BULKRED 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== BULKRED timing NOLOAD"
CASES=d1e2,d1e3,v1e7 ROUNDS=5 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16" "moe8_src|$L16 -DM8_BULKRED" "moe8_src|$L16 -DM8_HOIST -DM8_BULKRED" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== BULKRED timing real"
L16R="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED"
CASES=d1e2,d1e3,v1e7 ROUNDS=5 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16R" "moe8_src|$L16R -DM8_BULKRED" "moe8_src|$L16R -DM8_HOIST -DM8_BULKRED" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
