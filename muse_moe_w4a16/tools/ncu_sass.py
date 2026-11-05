"""Per-SASS-instruction warp-stall samples from `ncu --page source --csv --print-source sass` output.
usage: python tools/ncu_sass.py file.csv [top N | lo-hi hex address range]"""
import csv, sys, collections
rows = list(csv.reader(open(sys.argv[1])))
hdr = None; ins = []
for r in rows:
    if len(r) > 5 and ('Address' in r or 'Source' in r) and hdr is None and any(h.startswith('stall_') or 'Sampling' in h for h in r):
        hdr = r; continue
    if hdr is None or len(r) != len(hdr): continue
    d = dict(zip(hdr, r))
    a = d.get('Address') or d.get('# Address')
    if not a: continue
    try: addr = int(a, 16)
    except ValueError: continue
    st = collections.Counter()
    for h, v in d.items():
        if h.startswith('stall_') and '(Not Issued)' not in h:
            try: st[h[6:]] += int(v)
            except ValueError: pass
    try: allv = int(d.get('Warp Stall Sampling (All Samples)', '0') or 0)
    except ValueError: allv = 0
    ins.append((addr, d.get('Source', ''), allv, st))
tot = sum(x[2] for x in ins)
print('instructions', len(ins), 'total samples', tot)
agg = collections.Counter()
for x in ins: agg.update(x[3])
print('stall totals:', ', '.join(f'{k} {100 * v / max(1, tot):.1f}%' for k, v in agg.most_common(12)))
arg = sys.argv[2] if len(sys.argv) > 2 else '40'
if '-' in arg:
    lo, hi = (int(t, 16) for t in arg.split('-'))
    sel = [x for x in ins if lo <= x[0] < hi]
else:
    sel = sorted(ins, key=lambda x: -x[2])[:int(arg)]
for addr, src, allv, st in sel:
    print(f"{addr:#07x} {allv:6d} {src.strip()[:60]:60s} | " + ', '.join(f'{k} {v}' for k, v in st.most_common(4)))
