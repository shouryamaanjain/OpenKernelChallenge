"""Map SASS addresses (nvdisasm -g listing) to source functions of cuda.cu: per function, the address ranges its
instructions occupy (inlined code counts for the callee's lines). usage: codemap.py listing.sass cuda.cu"""
import re, sys, collections, bisect
sass, src = sys.argv[1], sys.argv[2]
lines = open(src).read().split('\n')
starts = []  # (line_no, name)
for i, l in enumerate(lines, 1):
    m = re.match(r'^(?:__device__|__global__|static __device__)[^(]*?\b(\w+)\s*\(', l)
    if m and not l.rstrip().endswith(';'):
        starts.append((i, m.group(1)))
st_lines = [s[0] for s in starts]
def fn_of(ln):
    k = bisect.bisect_right(st_lines, ln) - 1
    return starts[k][1] if k >= 0 else '?'
cur = None
addr_fn = []
for l in open(sass):
    m = re.search(r'//## File ".*", line (\d+)', l)
    if m:
        cur = int(m.group(1)); continue
    m = re.match(r'\s+/\*([0-9a-f]{4,})\*/', l)
    if m and cur is not None:
        addr_fn.append((int(m.group(1), 16), fn_of(cur)))
# runs
runs = []
for a, f in addr_fn:
    if runs and runs[-1][2] == f and a - runs[-1][1] <= 0x40:
        runs[-1][1] = a
    else:
        runs.append([a, a, f])
tot = collections.Counter()
for a0, a1, f in runs:
    tot[f] += (a1 - a0) // 16 + 1
print('function: instructions (KB) and runs (start KB-end KB)')
byf = collections.defaultdict(list)
for a0, a1, f in runs:
    byf[f].append((a0, a1))
for f, n in tot.most_common():
    rs = byf[f]
    big = [r for r in rs if (r[1] - r[0]) >= 0x200]
    print(f'{f:28s} {n * 16 / 1024:6.1f} KB  runs {len(rs):4d}  span {rs[0][0] / 1024:6.1f}-{rs[-1][1] / 1024:6.1f} KB  big: ' +
          ' '.join(f'{r[0] / 1024:.1f}-{r[1] / 1024:.1f}' for r in big[:8]))
