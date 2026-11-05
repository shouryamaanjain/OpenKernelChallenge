"""Which source lines produce which LDG/STG variants (nvdisasm -g listing). usage: ldgmap.py listing.sass cuda.cu"""
import re, sys, collections
sass, src = sys.argv[1], sys.argv[2]
lines = open(src).read().split('\n')
cur = None
cnt = collections.Counter()
for l in open(sass):
    m = re.search(r'//## File "(.*)", line (\d+)', l)
    if m:
        cur = (m.group(1).split('/')[-1], int(m.group(2))); continue
    m = re.search(r'\b((?:LDG|STG|LD|ST)\.E[A-Z0-9_.]*)', l)
    if m and cur:
        cnt[(m.group(1), cur)] += 1
for (op, (fn, ln)), c in sorted(cnt.items(), key=lambda x: (x[0][0], x[0][1])):
    txt = lines[ln - 1].strip()[:90] if fn == 'cuda.cu' else ''
    print(f'{op:28s} x{c:3d}  {fn}:{ln}: {txt}')
