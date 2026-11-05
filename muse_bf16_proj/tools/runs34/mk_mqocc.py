# mq OCC (Nov 3 evening): small mq CTAs (C = 4 consumer warps, 160 threads) with __launch_bounds__ minBlocks 2 / 3
# (mq ABL 65536 -> 2, 131072 -> 3), so 2-3 CTAs share an SM: 256-288 CTAs at m = 32 instead of 108-128.
# Why (RESEARCH.md Session 38): on the H200 every m = 32 TMA-ring CTA streams ~33 GB/s whatever the total (qkv 108 CTAs
# 3.5 TB/s, pooler / unpooler 128 CTAs 4.2 TB/s), so the m = 32 shapes are per-CTA bound; several CTAs per SM should
# reach the DRAM limit (qkv m=32 ~ -1.4 us judge, pooler / unpooler ~ -0.5..-1 us) if the cap is per CTA, not per SM.
#   python3 scratch/runs34/mk_mqocc.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
w0 = s.index("\nnamespace mq {"); w1 = s.index("}  // namespace mq\n", w0)
ns = s[w0:w1]
def subn(old, new, where='ns', cnt=1):
    global ns, s
    if where == 'ns':
        assert ns.count(old) == cnt, ('ns', ns.count(old), old[:90]); ns = ns.replace(old, new)
    else:
        assert s.count(old) == cnt, ('s', s.count(old), old[:90]); s = s.replace(old, new)
subn("__global__ void __launch_bounds__(Cfg<MT, NRG, P, Q, NS, ILV, ABL, S>::THREADS, 1)\n",
     "__global__ void __launch_bounds__(Cfg<MT, NRG, P, Q, NS, ILV, ABL, S>::THREADS, (ABL & 131072) ? 3 : ((ABL & 65536) ? 2 : 1))   // OCC (mk_mqocc.py)\n")
s = s[:w0] + ns + s[w1:]
# instantiations (MT, NRG, P, Q, NS, ILV, ABL, S): family A = NRG 1 x P 4 (56 KB smem, 3 per SM), B = NRG 2 x P 2 (80 KB, 2 per SM)
A3, B2 = 256 + 131072, 256 + 65536
INST = [(4, 1, 4, 2, 4, 1, A3, 1), (4, 1, 4, 2, 4, 1, A3, 2),   # cluster S <= NSTR (mq static_assert)
        (4, 2, 2, 2, 4, 1, B2, 2), (4, 2, 2, 2, 4, 1, B2, 4)]
m_ = re.search(r"#define MQ_LIST\(X\) (X\(.*\))\n", s)
assert m_ and s.count("#define MQ_LIST(X) X(1, 1, 8, 2, 8, 1, 256, 1)") == 1
if '--o32' in sys.argv: INST = [(4, 1, 4, 2, 4, 1, A3, 1)]
s = s.replace(m_.group(0), "#define MQ_LIST(X) " + m_.group(1) + " " + " ".join(f"X{t}" for t in INST) + "\n", 1)
k0 = s.index("\nCANDS = {"); e0c = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0c + 2])
add = {   # CTAs: pooler 128 x 2 (A) / 64 x 4 (B); unpooler 256 / 128 x 2; qkv 72 x 2 / 36 x 4; o 256 / 128 x 2
    ('pooler', 32): [('mq', 4, 1, 4, 2, 4, 1, A3, 2), ('mq', 4, 2, 2, 2, 4, 1, B2, 4)],
    ('unpooler', 32): [('mq', 4, 1, 4, 2, 4, 1, A3), ('mq', 4, 2, 2, 2, 4, 1, B2, 2)],
    ('qkv_gate', 32): [('mq', 4, 1, 4, 2, 4, 1, A3, 2), ('mq', 4, 2, 2, 2, 4, 1, B2, 4)],
    ('o', 32): [('mq', 4, 1, 4, 2, 4, 1, A3), ('mq', 4, 2, 2, 2, 4, 1, B2, 2)],
}
if '--o32' in sys.argv:   # v149: only the H200 winner (o m=32 family A, exp42 630fbb7e: 9.95 vs ol 10.14)
    INST_KEEP = [(4, 1, 4, 2, 4, 1, A3, 1)]
    add = {('o', 32): [('mq', 4, 1, 4, 2, 4, 1, A3)]}
for key, cs in add.items():
    for c in cs:
        if c not in cd[key]: cd[key] = list(cd[key]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0c + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; OCC instantiations', len(INST), 'cands', sum(len(v) for v in add.values()))
