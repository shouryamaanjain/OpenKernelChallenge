cd /work/muse_decode_layer/dev
L16="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED"
echo "== NOLOAD"
CASES=d1e2,d1e3,v1e7 ROUNDS=5 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src_pre_ovh|$L16 -DM8_NOLOAD" "moe8_src|$L16 -DM8_NOLOAD" "moe8_src_pre_ovh|-DM8_NOLOAD" "moe8_src|-DM8_NOLOAD" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
echo "== real"
CASES=d1e2,d1e3,v1e7 ROUNDS=5 python3 moe8_time.py /work/muse_decode_layer/sub_v169.py "moe8_src_pre_ovh|$L16" "moe8_src|$L16" "moe8_src_pre_ovh|" "moe8_src|" 2>&1 | grep -v 'Warn\|\[pj\]\|^lt \|ptxas'
