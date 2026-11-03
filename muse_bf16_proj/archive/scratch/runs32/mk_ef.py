# EF (rd code bit 62 -> MX template bit 4, on top of exp23's bits: 58 MX, 59-60 UNR, 61 ACC2): rd's streamed weight
# loads carry an L2::evict_first cache policy (created once per thread at kernel start), so the 50 MB weight stream
# does not push x out of L2 between its re-reads by other CTAs at m = 16 / 32 (H200 [diag] nox: x loads cost 0.19-0.45 us
# at m = 16). The global RD_EVICT_FIRST switch was only ever tried on the H100 (no gain); this is a per-candidate twin.
#   python3 scratch/runs32/mk_ef.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 59) & 3) << 1) | (((c >> 61) & 1) << 3)); }   // MX & 1: MX, & 2: UN4, & 4: UNF, & 8: ACC2',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 59) & 3) << 1) | (((c >> 61) & 3) << 3)); }   // MX & 1: MX, & 2: UN4, & 4: UNF, & 8: ACC2, & 16: EF')
_r = s.index('namespace rd {\n')
_i = s.index('DEV uint4 ldx(const void* p) {', _r)
s = s[:_i] + """// EF (MX & 16): the weight stream's loads with an L2 evict_first policy (pol from createpolicy at kernel start)
template <int MX_> DEV uint4 ldwe(const void* p, uint64_t pol) {
  if constexpr ((MX_ & 16) != 0) {
    uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
  } else {
    return ldw(p);
  }
}
""" + s[_i:]
a = s.index('template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1, int MX = 0>')
b = s.index('// rr: the FP32 router as BF16 hi + lo', a)
body = s[a:b]
# the policy register, created once right at the top of the kernel body
head_end = body.index('{', body.index('kern(')) + 1
body = body[:head_end] + "\n  uint64_t efpol_ = 0;\n  if constexpr ((MX & 16) != 0) asm volatile(\"createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\" : \"=l\"(efpol_));" + body[head_end:]
n0 = body.count('ldw(')
body = body.replace('ldw(', 'ldwe<MX>(')
# ldwe<MX>(p) -> ldwe<MX>(p, efpol_): every call has a single pointer argument ending at the matching ')'
out, i = [], 0
tag = 'ldwe<MX>('
while True:
    j = body.find(tag, i)
    if j < 0: out.append(body[i:]); break
    out.append(body[i:j + len(tag)])
    depth, q = 1, j + len(tag)
    while depth:
        ch = body[q]
        if ch == '(': depth += 1
        elif ch == ')': depth -= 1
        q += 1
    out.append(body[j + len(tag):q - 1] + ', efpol_)')
    i = q
body = ''.join(out)
s = s[:a] + body + s[b:]
print('rd::kern weight loads rewritten:', n0)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'rd' and not (c[5] >> 62) & 1, c
    key = (layer, int(m))
    assert c in cd[key], ('base not in bucket', key, c)
    base = [e for e in have if e[:4] == tuple(c[1:5]) and e[5] == c[5]]
    assert base, ('no RDX for', c)
    t = c[:5] + (c[5] | (1 << 62),)
    if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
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
print(SRC, '->', DST, len(s.encode()), 'bytes; EF twins', len(added), '; RDX +', len(newx))
for k_, t in added: print('  ', k_, t)
