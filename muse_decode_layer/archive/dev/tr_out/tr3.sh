cd /work/muse_decode_layer/dev
L16="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED"
S4="-DM8_NCW=16 -DM8_NSLOT=4 -DM8_NPK=1 -DM8_NOFUSED"
echo "== correctness L16 PROG BULKRED HOIST / S4 PROG BULKRED HOIST"
CASES='d1,v1,d8,d16,d32' REPS=10 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py $L16 -DM8_PROG -DM8_BULKRED -DM8_HOIST 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
CASES='d1,v1,d8,d16,d32' REPS=10 python3 moe8_rep.py /work/muse_decode_layer/sub_v169.py $S4 -DM8_PROG -DM8_BULKRED -DM8_HOIST 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== timing NOLOAD: base | noearlybq | prog | prog+bulk | prog+bulk+hoist | s4+prog+bulk+hoist"
CASES=d1e2,d1e3,v1e7 ROUNDS=5 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16 -DM8_NOLOAD" "moe8_src|$L16 -DM8_NOLOAD -DM8_NOEARLYBQ" "moe8_src|$L16 -DM8_NOLOAD -DM8_PROG" "moe8_src|$L16 -DM8_NOLOAD -DM8_PROG -DM8_BULKRED" "moe8_src|$L16 -DM8_NOLOAD -DM8_PROG -DM8_BULKRED -DM8_HOIST" "moe8_src|$S4 -DM8_NOLOAD -DM8_PROG -DM8_BULKRED -DM8_HOIST" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== timing real: base | noearlybq | prog | prog+bulk | prog+bulk+hoist | s4+prog+bulk+hoist"
CASES=d1e2,d1e3,v1e7 ROUNDS=5 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16" "moe8_src|$L16 -DM8_NOEARLYBQ" "moe8_src|$L16 -DM8_PROG" "moe8_src|$L16 -DM8_PROG -DM8_BULKRED" "moe8_src|$L16 -DM8_PROG -DM8_BULKRED -DM8_HOIST" "moe8_src|$S4 -DM8_PROG -DM8_BULKRED -DM8_HOIST" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
