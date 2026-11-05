"""Map STL/LDL (spill) instructions in an nvdisasm -g listing to source lines."""
import re, sys, collections
sass, src = sys.argv[1], sys.argv[2]
lines = open(src).read().split('\n')
cnt = collections.Counter()
cur = None
for l in open(sass):
    m = re.search(r'line (\d+)', l)
    if m and '//##' in l:
        cur = int(m.group(1))
    if re.search(r'\b(STL|LDL)(\.\w+)*\b', l):
        cnt[cur] += 1
for ln, c in sorted(cnt.items(), key=lambda x: (x[0] or 0)):
    print(f'{c:4d} x line {ln}: {lines[ln - 1].strip()[:110] if ln else "?"}')
