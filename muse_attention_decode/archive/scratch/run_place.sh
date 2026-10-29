#!/bin/bash
cd /work/muse_attention_decode
for c in 4 7 8; do
echo "== C=$c"
flock /work/.gpu.lock timeout 600 python scratch/tl/tl_clk_cta.py scratch/tl/sub_v315tl1s_c$c.py 4 63,10,12,14 2>&1 | grep -v Warn > /tmp/pl_$c.txt
python3 - << PY
import collections, statistics as st
rows = []
for l in open("/tmp/pl_$c.txt"):
    p = l.split()
    if len(p) == 5 and p[0].isdigit(): rows.append((int(p[0]), float(p[1]), [float(x) for x in p[2:]]))
cnt = collections.Counter(int(r[1]) for r in rows)
pm = [r[2][0] for r in rows if r[2][0] == r[2][0]]; stv = [r[2][2] for r in rows if r[2][2] == r[2][2]]
print("CTAs", len(rows), "SMs", len(cnt), "doubled SMs", sum(1 for v in cnt.values() if v >= 2), "pre-push p50 %.2f max %.2f" % (st.median(pm), max(pm)), "stored p50 %.2f max %.2f" % (st.median(stv), max(stv)) if stv else "")
PY
done
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 4,4,4 sub_v315.py scratch/tl/../../sub_v315.py 2>&1 | grep -v Warn | tail -1
echo DONE
