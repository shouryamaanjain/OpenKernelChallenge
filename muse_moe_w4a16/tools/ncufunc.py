"""Aggregate ncu warp-stall samples (SourceCounters, exported with --page source --print-source cuda,sass --csv) by CUDA
function. usage: python tools/ncufunc.py report.csv cuda.cu [top]"""
import csv, re, sys, collections
rows = list(csv.reader(open(sys.argv[1])))
src = open(sys.argv[2]).read().splitlines()
top = int(sys.argv[3]) if len(sys.argv) > 3 else 25
# function ranges: a line starting a definition (__device__/__global__/template ... name(...) {), until the next one
starts = []
for i, ln in enumerate(src, 1):
    m = re.match(r'\s*(?:template\s*<[^>]*>\s*)?(?:__device__|__global__|static __device__)[^(]*?\b(\w+)\s*\(', ln)
    if m and not ln.strip().endswith(';'):
        starts.append((i, m.group(1)))
def func_of(line):
    name = '?'
    for s, n in starts:
        if s <= line: name = n
        else: break
    return name
hdr = None
for r in rows:
    if r and r[0] == 'Line No':
        hdr = r; break
ci = {h: i for i, h in enumerate(hdr)}
# columns repeat 'Source' twice; the sample column is the first 'Warp Stall Sampling (All Samples)'
samp_col = hdr.index('Warp Stall Sampling (All Samples)')
reasons = [h for h in hdr if h.startswith('stall_') and '(Not Issued)' not in h]
rcols = {h: hdr.index(h) for h in reasons}
per_f = collections.defaultdict(lambda: collections.Counter())
per_line = collections.Counter()
cur = None
for r in rows[rows.index(hdr) + 1:]:
    if len(r) < len(hdr): continue
    if r[0] != '':
        try: cur = int(r[0])
        except: cur = None
        continue
    if cur is None or r[2] in ('-', '...'): continue
    try: s = int(r[samp_col])
    except: continue
    f = func_of(cur)
    per_f[f]['total'] += s
    per_line[(f, cur)] += s
    for h, c in rcols.items():
        try: per_f[f][h] += int(r[c])
        except: pass
tot = sum(c['total'] for c in per_f.values())
print(f'total samples {tot}')
for f, c in sorted(per_f.items(), key=lambda x: -x[1]['total'])[:top]:
    rs = sorted(((h[6:], v) for h, v in c.items() if h != 'total' and v > 0), key=lambda x: -x[1])[:5]
    print(f"{f:28s} {c['total']:8d} {100 * c['total'] / tot:5.1f}% | " + ' '.join(f'{h}:{100 * v / max(c["total"], 1):.0f}%' for h, v in rs))
print('top lines:')
for (f, l), s in per_line.most_common(15):
    print(f'  {100 * s / tot:5.1f}% {f}:{l}: {src[l - 1].strip()[:110]}')
