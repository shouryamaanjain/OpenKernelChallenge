# v148 = a superset build (exp26 / exp30) minus the candidate families tonight's H200 checks rejected.
#   python3 scratch/runs32/mk_v148.py <src.py> <dst.py> <module> [--drop-bits 44,45,61] [--drop-cands "layer:m:(cand)" ...]
#                                     [--drop-dgstag] [--drop-mqstag] [--drop-wqstag] [--drop-ogstag] [--drop-wqxstag]
#                                     [--drop-new-shapes] [--incumbents scratch/runs33/incumbents2.py]
# rd code bits (exp26 numbering): 59 UN4, 60 UNF, 61 ACC2, 62 EF, 44-45 TPL. Other flags: dg stagger (dg code >= 10000),
# mq stagger (ABL & 12288), wq stagger (14-field tuples), og stagger (7-field og tuples), new rd shapes of exp27
# ((1,1,8,4) / (1,1,4,8) qkv, (1,1,8,8) unpooler slice). Never empties a bucket (asserts).
import ast, re, sys
args = sys.argv[1:]
SRC, DST, MOD = args[:3]
opts = args[3:]
drop_bits, drop_c, flags, inc_file = [], [], set(), None
i = 0
while i < len(opts):
    o = opts[i]
    if o == '--drop-bits': drop_bits = [int(b) for b in opts[i + 1].split(',')]; i += 2; continue
    if o == '--drop-cands':
        i += 1
        while i < len(opts) and not opts[i].startswith('--'):
            l, m, t = opts[i].split(':', 2); drop_c.append(((l, int(m)), ast.literal_eval(t))); i += 1
        continue
    if o == '--incumbents': inc_file = opts[i + 1]; i += 2; continue
    flags.add(o); i += 1
s = open(SRC).read()
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
NEWRD = {(1, 1, 8, 4), (1, 1, 4, 8), (1, 1, 8, 8)}
def dropped(key, c):
    if (key, c) in drop_c: return True
    if c[0] == 'rd':
        if any((c[5] >> b) & 1 for b in drop_bits): return True
        if '--drop-new-shapes' in flags and tuple(c[1:5]) in NEWRD: return True
    if c[0] == 'dg' and '--drop-dgstag' in flags and c[4] >= 10000: return True
    if c[0] == 'mq' and '--drop-mqstag' in flags and c[7] & (4096 | 8192): return True
    if c[0] == 'wq' and '--drop-wqstag' in flags and len(c) > 13: return True
    if c[0] == 'og' and '--drop-ogstag' in flags and len(c) > 6: return True
    if c[0] == 'wqx' and '--drop-wqxstag' in flags and c[4] & (128 | 512): return True
    return False
out, n_drop = {}, 0
for key, v in cd.items():
    keep = [c for c in v if not dropped(key, c)]
    assert keep, ('bucket emptied', key)
    n_drop += len(v) - len(keep)
    out[key] = keep
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(out.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
if inc_file:   # replace the tuner's incumbent table (mk_tune4.py) with the given one
    new_inc = open(inc_file).read().strip()
    m_ = re.search(r"\nINCUMBENT = \{.*?\}\n", s, re.S)
    assert m_, 'no INCUMBENT table'
    inc_d = eval(new_inc.split('=', 1)[1])
    for k_, c_ in inc_d.items():
        assert k_ in out and c_ in out[k_], ('incumbent not in CANDS', k_, c_)
    s = s[:m_.start()] + "\n" + new_inc + "\n" + s[m_.end():]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; dropped', n_drop, 'candidates; total', sum(len(v) for v in out.values()))
