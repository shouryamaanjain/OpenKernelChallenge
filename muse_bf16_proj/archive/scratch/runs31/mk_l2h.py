# L2H (rd code bit 59 -> MX template bit 1): rd::kern's weight loads carry the L2::256B prefetch-size hint
# (ld.global.nc.L1::no_allocate.L2::256B.v4.u32), so each L2 miss asks DRAM for the 256-byte block (two lines) at once.
# Same bytes, same registers; MX & 1 keeps meaning the qkv MX strips. Adds L2H twins of the given candidates.
#   python3 scratch/runs31/mk_l2h.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)((c >> 58) & 1); }',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 59) & 1) << 1)); }   // MX & 1: MX, MX & 2: L2H')
sub1('''  if constexpr (MX) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''', '''  if constexpr (MX & 1) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''')
_r = s.index('namespace rd {\n')
_i = s.index('DEV uint4 ldx(const void* p) {', _r)
s = s[:_i] + """// L2H (MX & 2): the weight stream's loads with the L2::256B prefetch-size hint
template <int MX_> DEV uint4 ldwp(const void* p) {
  if constexpr ((MX_ & 2) != 0) {
    uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
  } else {
    return ldw(p);
  }
}
""" + s[_i:]
# rd::kern body: from its template line to the rr kernel's comment
a = s.index('template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1, int MX = 0>')
b = s.index('// rr: the FP32 router as BF16 hi + lo', a)
body = s[a:b]
n0 = body.count('ldw(')
body = body.replace('ldw(', 'ldwp<MX>(')
s = s[:a] + body + s[b:]
print('rd::kern weight loads rewritten:', n0)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
KB = {'pooler': 128, 'qkv_gate': 128, 'o': 16, 'unpooler': 64}
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'rd' and not (c[5] >> 59) & 1, c
    key = (layer, int(m))
    assert c in cd[key], ('base not in bucket', key, c)
    t = c[:5] + (c[5] | (1 << 59),)
    if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
    # the base's own RDX entry (same MT, ST, WK, S, KUC) with the new code
    base = [e for e in have if e[:4] == tuple(c[1:5]) and e[5] == c[5]]
    assert base, ('no RDX for', c)
    e = base[0][:5] + (t[5],)
    if e not in have and e not in newx: newx.append(e)
s = s.replace(xl.group(0), xl.group(0) + ''.join(f' RDX({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; L2H twins', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
