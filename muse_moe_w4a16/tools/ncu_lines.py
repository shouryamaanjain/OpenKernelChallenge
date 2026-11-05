"""Top source lines by warp-stall samples from `ncu --page source --csv --print-source cuda,sass` output."""
import csv, sys, collections
rows = list(csv.reader(open(sys.argv[1])))
hdr = None
agg = collections.defaultdict(lambda: collections.Counter())
src = {}
for r in rows:
    if len(r) > 5 and r[0] == 'Line No':
        hdr = r
        continue
    if hdr is None or len(r) != len(hdr) or not r[0].isdigit():
        continue
    if r[2] != '-':  # SASS rows carry an address; keep CUDA-source rows only
        continue
    ln = int(r[0]); src[ln] = r[1]
    for i, h in enumerate(hdr):
        if h.startswith('stall_') and '(Not Issued)' not in h:
            try: agg[ln][h[6:]] += int(r[i])
            except ValueError: pass
        if h == 'Warp Stall Sampling (All Samples)':
            try: agg[ln]['ALL'] += int(r[i])
            except ValueError: pass
tot = sum(c['ALL'] for c in agg.values())
print('total samples', tot)
for ln, c in sorted(agg.items(), key=lambda x: -x[1]['ALL'])[:int(sys.argv[2]) if len(sys.argv) > 2 else 40]:
    top = ', '.join(f'{k} {v}' for k, v in c.most_common(5) if k != 'ALL')
    print(f"{c['ALL']:6d} {100*c['ALL']/tot:5.1f}% L{ln:5d} {src[ln].strip()[:70]:70s} | {top}")
