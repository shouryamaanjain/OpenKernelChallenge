#!/bin/bash
cd /work/muse_attention_decode
for ci in 2 1 4; do for pol in 0 1 2; do
flock /work/.gpu.lock timeout 600 python scratch/tl/tl_clk_cta.py scratch/tl/sub_v335tl_p$pol.py $ci 63,10,14 2>&1 | grep -v Warn > /tmp/pl.txt
python3 - << PY
import collections, statistics as st
rows = []
for l in open("/tmp/pl.txt"):
    p = l.split()
    if len(p) == 4 and p[0].isdigit(): rows.append((int(p[0]), float(p[1]), [float(x) for x in p[2:]]))
cnt = collections.Counter(int(r[1]) for r in rows)
pm = [r[2][0] for r in rows if r[2][0] == r[2][0]]
print("case $ci policy $pol: CTAs", len(rows), "SMs", len(cnt), "doubled", sum(1 for v in cnt.values() if v >= 2), "pre-push p50 %.2f max %.2f" % (st.median(pm), max(pm)))
PY
done; done
echo DONE
