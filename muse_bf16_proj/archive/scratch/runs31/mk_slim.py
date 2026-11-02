# Build <dst> = <src> minus kernel families that no CANDS entry uses any more (their namespaces, the comment block right
# above each, their host launchers, CPP_SRC declarations and load_inline function names). Python dispatch branches stay
# (never taken). Frees ~200 KB of the 1 MB budget and shortens the judge-side compile.
#   python3 scratch/runs31/mk_slim.py <src.py> <dst.py> <module>
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
DEAD_NS = ['sk15', 'sk16', 'mk', 'rt14', 'rtw', 'r8', 'rx', 'rtws', 'rtx', 'wqx64', 'arz', 'rrc']
DEAD_FN = ['sk15_run', 'sk16_run', 'mk_run', 'rt14_run', 'rtw_run', 'r8_tl_get', 'r8_run', 'rx_run', 'rtws_run', 'rtx_run',
           'wqx64_run', 'rrz_run', 'rrc_run']
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
kinds = {c[0] for v in cd.values() for c in v}
assert not kinds & {'sk15', 'sk16', 'mk', 'mkw', 'mke', 'mkr', 'rt14', 'rtw', 'rtwp', 'r8', 'rx', 'rtws', 'rtx', 'wqx64', 'rrz', 'rrc'}, kinds
n0 = len(src)
cut = 0


def drop(a, b):
    global src, cut
    cut += b - a
    src = src[:a] + src[b:]


for ns in DEAD_NS:
    m = re.search(r'^namespace ' + ns + r' \{', src, re.M)
    assert m, ns
    endtag = '}  // namespace ' + ns
    e = src.index(endtag, m.start()) + len(endtag)
    if src[e:e + 1] == '\n':
        e += 1
    a = m.start()
    # the comment block right above (consecutive // lines)
    while True:
        p = src.rfind('\n', 0, a - 1)
        line = src[p + 1:a - 1] if a > 0 else ''
        if line.lstrip().startswith('//'):
            a = p + 1
        else:
            break
    drop(a, e)
for fn in DEAD_FN:
    # definition in the CUDA source: "<ret> fn(" at column 0 up to the first "\n}\n"
    m = re.search(r'^(?:void|torch::Tensor|std::vector<int64_t>) ' + fn + r'\(', src, re.M)
    while m and src[m.start():].startswith('void ' + fn + '(torch::Tensor') and src.find('{', m.start()) > src.find(';', m.start()):
        # a declaration (CPP_SRC): handled below
        m = re.search(r'^(?:void|torch::Tensor|std::vector<int64_t>) ' + fn + r'\(', src[m.end():], re.M) and None
    defs = [mm for mm in re.finditer(r'^(?:void|torch::Tensor|std::vector<int64_t>) ' + fn + r'\(', src, re.M)]
    for mm in reversed(defs):
        brace, semi = src.find('{', mm.start()), src.find(';', mm.start())
        if semi < brace:   # declaration: drop through the ';' line
            e = src.index('\n', semi) + 1
            drop(mm.start(), e)
        else:              # definition: through the closing brace at column 0
            e = src.index('\n}\n', mm.start()) + 3
            drop(mm.start(), e)
fl = re.search(r'functions=\[([^\]]*)\]', src)
names = [x.strip().strip('"') for x in fl.group(1).split(',')]
keep = [x for x in names if x not in DEAD_FN]
src = src[:fl.start(1)] + ', '.join(f'"{x}"' for x in keep) + src[fl.end(1):]
for fn in DEAD_FN:
    assert not re.search(r'\b' + fn + r'\(', src.split('def _run(')[0].split('CPP_SRC = ')[0]), ('left in CUDA', fn)
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes (', n0 - len(src), 'removed )', 'functions', len(names), '->', len(keep))
