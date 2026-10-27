#!/bin/bash
# fine moe8 traces: run_tr.sh OUTDIR  (inside okc container paths)
O=$1
cd /work/muse_decode_layer/dev
L16="-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED -DM8_NOLOAD"
for w in 0 1; do FINE=1 python3 moe8_tr.py /work/muse_decode_layer/sub_v169.py $L16 -DM8_TRW=$w > $O/l16_w$w.txt 2>&1; done
FINE=1 python3 moe8_tr.py /work/muse_decode_layer/sub_v169.py $L16 -DM8_NORED -DM8_TRW=0 > $O/l16_nored_w0.txt 2>&1
for w in 0 1; do FINE=1 python3 moe8_tr.py /work/muse_decode_layer/sub_v169.py -DM8_NOLOAD -DM8_TRW=$w > $O/w8_w$w.txt 2>&1; done
echo done > $O/DONE
