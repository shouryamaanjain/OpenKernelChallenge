# dg stagger (STG code + 10000 k -> template SG = 250 k ns): the producer issues stage 0, sleeps SG ns, then the rest of
# the ring, so every CTA's first stage (x 16 KB + W tile) is ahead of the other CTAs' later stages in the DRAM queues and
# lands earlier (probe_dgtl: first stage 1.54-1.79 us with the whole 7-stage ring requested at t = 0; the dg loop is
# smem-bound, so an earlier consumer start moves the loop end). Adds twins ('dg', MT, NC, CL, code + 10000 k).
#   python3 scratch/runs32/mk_dgstag.py <src.py> <dst.py> <module> "layer:m:(cand):k" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('''template <int MT, int NC, int CL, int STG, bool PUSH = false, int RS = 0>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap xmap''', '''template <int MT, int NC, int CL, int STG, bool PUSH = false, int RS = 0, int SG = 0>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap xmap''')
sub1('''    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KS; s++) issue(s);
    if (CL > 1) mbar_expect_tx(s2u(rbar), GG::RECV);   // the slices of the other ranks land here''',
     '''    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (SG > 0) {   // stagger: stage 0 first, the rest of the ring SG ns later
      issue(0);
      __nanosleep(SG);
      for (int s = 1; s < STG && s < KS; s++) issue(s);
    } else {
      for (int s = 0; s < STG && s < KS; s++) issue(s);
    }
    if (CL > 1) mbar_expect_tx(s2u(rbar), GG::RECV);   // the slices of the other ranks land here''')
sub1('''#define DGX(mt, nc, cl, stg, push, code, rs)                                                                            \\
  if (MT == mt && NC == nc && CL == cl && STG == code) {                                                            \\
    using GG = dg::Geo<mt, nc, cl, stg, push>;                                                                      \\
    auto kf = dg::kern<mt, nc, cl, stg, push, rs>;                                                                      \\''',
     '''#define DGPRS(mt, nc, cl, stg, k) DGXS(mt, nc, cl, stg, true, (stg + 1100 + 10000 * k), 1, (250 * k))
#define DGX(mt, nc, cl, stg, push, code, rs) DGXS(mt, nc, cl, stg, push, code, rs, 0)
#define DGXS(mt, nc, cl, stg, push, code, rs, sg)                                                                       \\
  if (MT == mt && NC == nc && CL == cl && STG == code) {                                                            \\
    using GG = dg::Geo<mt, nc, cl, stg, push>;                                                                      \\
    auto kf = dg::kern<mt, nc, cl, stg, push, rs, sg>;                                                                  \\''')
sub1('''  DGPR(128, 80, 4, 7)
  TORCH_CHECK(false, "dg: no instantiation for MT="''', '''  DGPR(128, 80, 4, 7) DGPRS(128, 80, 4, 7, 1) DGPRS(128, 80, 4, 7, 2)
  TORCH_CHECK(false, "dg: no instantiation for MT="''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
added = []
for spec in sys.argv[4:]:
    layer, m, rest = spec.split(':', 2)
    tup, k = rest.rsplit(':', 1)
    c = ast.literal_eval(tup)
    assert c[0] == 'dg' and c[4] == 1107, c
    key = (layer, int(m))
    assert c in cd[key], ('base not in bucket', key, c)
    t = c[:4] + (c[4] + 10000 * int(k),)
    if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; dg stagger twins', len(added))
for k_, t in added: print('  ', k_, t)
