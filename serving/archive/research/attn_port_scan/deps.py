import re, sys
src = open(sys.argv[1]).read().split('\n')
N = len(src)
# top-level symbol definitions: DEVI functions, constexpr ints/floats, #define macros, structs, templates of DEVI
defs = {}  # name -> (start, end)
i = 0
def find_end(i):
    # from line i (0-based), find end of brace block if a '{' appears before ';' else that line
    depth = 0; started = False
    for j in range(i, N):
        line = re.sub(r'//.*', '', src[j])
        line = re.sub(r'"(\\.|[^"])*"', '""', line)
        for ch in line:
            if ch == '{': depth += 1; started = True
            elif ch == '}': depth -= 1
            elif ch == ';' and not started and depth == 0:
                return j
        if started and depth == 0:
            return j
    return N - 1
kern_ranges = {}
while i < N:
    l = src[i]
    m = None
    if l.startswith('#define'):
        m = re.match(r'#define\s+(\w+)', l); name = m.group(1)
        j = i
        while src[j].rstrip().endswith('\\'): j += 1
        defs[name] = (i, j); i = j + 1; continue
    if re.match(r'^(template\s*<[^>]*>\s*)?DEVI\b', l) or re.match(r'^(constexpr|struct)\b', l) or re.match(r'^__global__', l) or (l.startswith('template') and i+1 < N and src[i+1].startswith('__global__')):
        start = i
        if l.startswith('template') and not 'DEVI' in l and src[i+1].startswith('__global__'):
            i += 1; l = src[i]
        if l.startswith('__global__'):
            m = re.search(r'(\w+)\s*\(', l.split('__global__')[1].replace('__launch_bounds__','').replace('__maxnreg__',''))
            # name before '(Params'
            m = re.search(r'(\w+)\((Params|int\*)', l)
            name = m.group(1)
        elif l.startswith('struct'):
            name = re.match(r'struct\s+(\w+)', l).group(1)
        elif l.startswith('constexpr'):
            m = re.match(r'constexpr\s+[\w:]+\s+(\w+)', l); name = m.group(1)
        else:
            m = re.search(r'DEVI\s+[\w:<>,\s\*&]+?\s(\w+)\s*\(', l); name = m.group(1) if m else 'anon%d' % i
        end = find_end(i)
        defs[name] = (start, end); i = end + 1; continue
    i += 1
names = sorted(defs, key=lambda n: defs[n][0])
ident = re.compile(r'\b[A-Za-z_]\w*\b')
def uses(a, b):
    toks = set()
    for j in range(a, b + 1):
        line = re.sub(r'//.*', '', src[j])
        toks.update(ident.findall(line))
    return toks
use = {n: (uses(*defs[n]) & set(defs)) - {n} for n in names}
def closure(roots):
    seen = set(); st = list(roots)
    while st:
        x = st.pop()
        if x in seen: continue
        seen.add(x); st.extend(use.get(x, ()))
    return seen
def nbytes(ns):
    return sum(sum(len(src[j]) + 1 for j in range(defs[n][0], defs[n][1] + 1)) for n in ns)
def nlines(ns):
    return sum(defs[n][1] - defs[n][0] + 1 for n in ns)
kernels = [n for n in names if n.endswith('_kernel')]
if len(sys.argv) > 2:
    roots = sys.argv[2].split(',')
    cl = closure(roots)
    helpers = sorted([n for n in cl if n not in roots], key=lambda n: defs[n][0])
    print('roots', roots, 'kernels lines/bytes', nlines(roots), nbytes(roots))
    print('helpers in closure (%d): lines %d bytes %d' % (len(helpers), nlines(helpers), nbytes(helpers)))
    print(' '.join('%s@%d-%d' % (h, defs[h][0]+1, defs[h][1]+1) for h in helpers))
    others = [k for k in kernels if k in cl and k not in roots]
    print('other kernels pulled in:', others)
else:
    for k in kernels:
        print(k, defs[k][0]+1, defs[k][1]+1, sorted(use[k] & set(kernels)))
    tot = nbytes(names); print('all defs bytes', tot, 'file bytes', sum(len(x)+1 for x in src))
