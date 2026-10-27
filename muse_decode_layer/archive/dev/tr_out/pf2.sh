cd /work/muse_decode_layer/dev
L16="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED"
echo "== real: NOPFIRST | PFIRST | PFIRST T=1 only"
CASES=d1e2,d1e3,v1e7,v1e5 ROUNDS=8 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16 -DM8_NOPFIRST" "moe8_src|$L16" "moe8_src|$L16 -DM8_PF1" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== NOLOAD: NOPFIRST | PFIRST | PFIRST T=1 only"
CASES=d1e2,d1e3,v1e7,v1e5 ROUNDS=8 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src|$L16 -DM8_NOLOAD -DM8_NOPFIRST" "moe8_src|$L16 -DM8_NOLOAD" "moe8_src|$L16 -DM8_NOLOAD -DM8_PF1" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
