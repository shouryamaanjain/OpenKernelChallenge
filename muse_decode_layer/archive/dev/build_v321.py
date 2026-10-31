"""v321 = v318 + XGW in the embedded XMOE (T >= 17): no global gather phase. Phase A's activation producer is a full
warp that fills each stage's x slot straight from the moeprep rows (p.x, L2-resident) in the consumers' permuted layout
(uint4 ((r >> 3) * 32 + lane) * 8 + (r & 7), the four words the gather picked), then fence.proxy.async + a plain arrive on
the slot's full barrier. The gather pass, its xready signalling and the producer's xready polls disappear from the
prologue (H200 stamps: routed 2.2-4.6 us vs joined 5.4-9.7 us). Phase B is unchanged. Build define -DOKC_XGW=1 follows
the knob _X_XGW at call time (env MUSE_XGW, default 1).
usage: python dev/build_v321.py   (reads sub_v318.py, writes sub_v321.py)"""
SRC, OUT = "sub_v318.py", "sub_v321.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:150], n)
    s = s.replace(old, new)


rep("constexpr int WGS_SLOTS = 160;\n", "#ifndef OKC_XGW\n#define OKC_XGW 0\n#endif\nconstexpr int WGS_SLOTS = 160;\n")
# the producer warp stays whole in phase A
rep("""__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");
if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
__syncwarp();
WS_JOIN();
if ((threadIdx.x & 31) != 0) return;""", """__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");
if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
__syncwarp();
WS_JOIN();
const int xl = threadIdx.x & 31;
#if !OKC_XGW
if (xl != 0) return;
#endif""")
rep("""#pragma unroll 1
for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
if (gs == g1) gs = g0;
const int u = gs >> 4, st = gs & 15;
const int j = u >> ubl;
if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
if (j != curj) {""", """#if OKC_XGW
if (!pb) {   // v321: phase A x slots filled by the whole warp from the moeprep rows (no gather pass)
int cnt = 0, q0 = 0;
#pragma unroll 1
for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
if (gs == g1) gs = g0;
const int u = gs >> 4, st = gs & 15;
const int j = u >> ubl;
if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
if (j != curj) { curj = j; cnt = S.jC[j]; q0 = S.jS[j]; }
uint4* dst = reinterpret_cast<uint4*>(xring + xs * WGS_XS);
const int wo = 8 * ((xl >> 1) & 3) + 2 * (xl >> 3) + (xl & 1);
#pragma unroll 1
for (int r0 = 0; r0 < cnt; r0 += 8) {
uint4 v[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (r0 + k < cnt) {
const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[q0 + r0 + k] >> 3) * HD + st * 256) + wo;
v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
}
}
#pragma unroll
for (int k = 0; k < 8; ++k)
if (r0 + k < cnt) dst[((r0 >> 3) * 32 + xl) * 8 + k] = v[k];
}
asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
__syncwarp();
if (xl == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(S.bars + BX_F + xs)) : "memory");
if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
}
continue;
}
if (xl != 0) return;
#endif
#pragma unroll 1
for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
if (gs == g1) gs = g0;
const int u = gs >> 4, st = gs & 15;
const int j = u >> ubl;
if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
if (j != curj) {""")
# no gather pass
rep("""if (p.lfin && blockIdx.x == 0) for (int i = tid; i < p.M * 8; i += NT) p.posg[i] = S.pos[i];
wgs_gather(p, S);""", """if (p.lfin && blockIdx.x == 0) for (int i = tid; i < p.M * 8; i += NT) p.posg[i] = S.pos[i];
#if !OKC_XGW
wgs_gather(p, S);
#endif""")
# python: the build follows the knob
rep('''    xe = _X__ext(tuple(_X__main_defines(xs["sfx"])) + xs["sfx"])''',
    '''    xsf = tuple(d for d in xs["sfx"] if d != "-DOKC_XGW=1") + (("-DOKC_XGW=1",) if _X_XGW and xs["sfx"] else ())   # v321
    xe = _X__ext(tuple(_X__main_defines(xsf)) + xsf)''')
rep('''    prmt = _X_PRMT_SCALES and _X__scales_prmt_exact(weights["w13_sf"][:LOCAL_EXPERTS], weights["w2_sf"][:LOCAL_EXPERTS])
    return ("-DOKC_PRMTSC=1",) if prmt else ()''', '''    prmt = _X_PRMT_SCALES and _X__scales_prmt_exact(weights["w13_sf"][:LOCAL_EXPERTS], weights["w2_sf"][:LOCAL_EXPERTS])
    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    if prmt and _X_XGW:   # v321: the no-gather WGS build
        sfx = sfx + ("-DOKC_XGW=1",)
    return sfx''')
rep('''    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]''', '''    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    if prmt and _X_XGW:   # v321: compile (or reuse) the no-gather build
        state["sfx"] = state["sfx"] + ("-DOKC_XGW=1",)
    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]''')
rep("_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))",
    "_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))\n_X_XGW = bool(int(os.environ.get(\"MUSE_XGW\", \"1\")))   # v321: XMOE phase A x slots filled from the moeprep rows (no gather)")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()))
