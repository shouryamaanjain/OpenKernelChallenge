"""v314 = v310 + XMOE dynamic phase tail (OKC_WDYN): each phase's static stream-K ranges cover the first ~85% of its
cost (OKC_WDYNF / 256, boundary rounded up to a 16-stage segment, capped so the dynamic segments fit the fixup slots);
the rest is cut into fixed chunks of OKC_WDYND stages that CTAs claim in order (atomicAdd on a per-phase counter in the
int scratch, reset by lfin / the kernel end). The weight producer claims (one chunk ahead) and publishes chunk ids in a
16-entry smem ring that the activation producer and the consumers read in the same order (the weight producer can never
lead the slowest consumer warp by more than WGS_NS stages, so the ring cannot be overrun). Dynamic segments use fixup
slot G + (segment - D0/16) and the atom-last finish (no DF waits); the stage-counting fixup protocol is unchanged.
WGS_SLOTS 160 -> 448 (both builds). Knob _X_WDYN (env MUSE_WDYN, default 1); the run-time build follows the knob.
usage: python dev/build_v314.py   (reads sub_v310.py, writes sub_v314.py)"""
SRC, OUT = "sub_v310.py", "sub_v314.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:160], n)
    s = s.replace(old, new)


rep("_X_WGS_SLOTS = 160\n", "_X_WGS_SLOTS = 448\n")
rep("constexpr int WGS_SLOTS = 160;\n", """#ifndef OKC_WDYN
#define OKC_WDYN 0
#endif
#ifndef OKC_WDYNF
#define OKC_WDYNF 218
#endif
#ifndef OKC_WDYND
#define OKC_WDYND 4
#endif
static_assert(OKC_WDYND == 4 || OKC_WDYND == 8 || OKC_WDYND == 16, "WDYN chunk: 4, 8 or 16 stages");
constexpr int WGS_SLOTS = 448;
constexpr int WDYN_CTR = 1000;
""")
# smem: chunk ring + per-phase split
rep("#if OKC_WGS\nint wgr[4];\n#endif\n", """#if OKC_WGS
int wgr[4];
#if OKC_WDYN
int dq[16];
int dqn;
uint32_t wtotS[2];
int wD0[2], wD1[2], wnch[2];
#endif
#endif
""")
# static ranges over [0, D0); dynamic chunks over [D0, D1)
rep("""__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
const int nj = S.njF + S.njS;
wgs_prefix(S, nj);
wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
""", """#if OKC_WDYN
__device__ __forceinline__ uint32_t wgs_cost_at(const Smem& S, int nj, int pb, int s) {
const int sh = 9 - pb, j = s >> sh;
const int* pre = pb ? S.wcpB : S.wcp;
if (j >= nj) return (uint32_t)pre[nj];
return (uint32_t)pre[j] + (uint32_t)(s - (j << sh)) * (uint32_t)wgs_cost(pb, S.jC[j]);
}
#endif
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
#if OKC_WDYN
const uint32_t tot = S.wtotS[pb];
const int d0 = S.wD0[pb];
g0 = c == 0 ? 0 : wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
g1 = c == G - 1 ? d0 : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
if (g1 > d0) g1 = d0;
if (g0 > g1) g0 = g1;
#else
const uint32_t tot = pb ? S.wtotB : S.wtot;
g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
#endif
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
const int nj = S.njF + S.njS;
wgs_prefix(S, nj);
#if OKC_WDYN
for (int pb = 0; pb < 2; ++pb) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
const int d1 = nj << (9 - pb);
int d0 = d1;
if (d1 > 0 && tot > 0) {
const uint32_t tgt = (uint32_t)(((unsigned long long)tot * (unsigned long long)OKC_WDYNF) >> 8);
int sx = wgs_stage_at(S, nj, pb, tgt);
sx = ((sx + 15) >> 4) << 4;
const int cap = WGS_SLOTS - (int)gridDim.x;
if (cap <= 0) sx = d1;
else if (((d1 - sx) >> 4) > cap) sx = d1 - (cap << 4);
d0 = sx < d1 ? (sx > 0 ? sx : 0) : d1;
}
S.wD0[pb] = d0; S.wD1[pb] = d1; S.wnch[pb] = (d1 - d0) / OKC_WDYND;
S.wtotS[pb] = wgs_cost_at(S, nj, pb, d0);
}
S.dqn = 0;
#endif
wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
#if OKC_WDYN
const uint32_t tot = S.wtotS[pb];
#else
const uint32_t tot = pb ? S.wtotB : S.wtot;
#endif
""")
# chunk ring helpers (after wgs_split)
rep("""__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {""", """__device__ void wgs_ranges(const Params& p, Smem& S);
#if OKC_WDYN
__device__ __forceinline__ int wdyn_read(Smem& S, int& i) {   // the i-th published chunk id (-1: end of this phase)
while (*reinterpret_cast<volatile int*>(&S.dqn) <= i) __nanosleep(20);
__threadfence_block();
const int k = *reinterpret_cast<volatile int*>(&S.dq[i & 15]);
++i;
return k;
}
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {""")
# weight producer: static range, then claimed chunks (one claim ahead)
rep("""#pragma unroll 1
for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
if (gs == g1) gs = g0;
const int u = gs >> 4, st = gs & 15;
const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
uint64_t* bar = S.bars + BW_F + ws;
const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
}
}
}""", """auto issue = [&](int gs) {
const int u = gs >> 4, st = gs & 15;
const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
uint64_t* bar = S.bars + BW_F + ws;
const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
++n;
};
#pragma unroll 1
for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs) {
if (gs == g1) gs = g0;
issue(gs);
}
#if OKC_WDYN
{
const int nch = S.wnch[pb], d0 = S.wD0[pb];
int kn = atomicAdd(p.ctr + WDYN_CTR + pb, 1);
#pragma unroll 1
for (;;) {
const int k = kn < nch ? kn : -1;
S.dq[dqw & 15] = k;
__threadfence_block();
*reinterpret_cast<volatile int*>(&S.dqn) = ++dqw;
if (k < 0) break;
kn = atomicAdd(p.ctr + WDYN_CTR + pb, 1);
const int c0 = d0 + k * OKC_WDYND;
#pragma unroll 1
for (int gs = c0; gs < c0 + OKC_WDYND; ++gs) issue(gs);
}
}
#endif
}
}""")
rep("""__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
WS_JOIN();
if ((threadIdx.x & 31) != 0) return;
int ws = 0, n = 0;
uint32_t wph = 0;""", """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
WS_JOIN();
if ((threadIdx.x & 31) != 0) return;
int ws = 0, n = 0;
uint32_t wph = 0;
#if OKC_WDYN
int dqw = 0;
#endif""")
# activation producer: same sequence
rep("""#pragma unroll 1
for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
if (gs == g1) gs = g0;
const int u = gs >> 4, st = gs & 15;
const int j = u >> ubl;
if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
if (j != curj) {
curj = j;
npad = ((S.jC[j] + 7) >> 3) << 3;
jb = xsrc + (size_t)S.jrow[j] * HD;
if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
}
if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
uint64_t* bar = S.bars + BX_F + xs;
const uint32_t bytes = (uint32_t)npad * 512u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
}
}
}""", """auto xissue = [&](int gs) {
const int u = gs >> 4, st = gs & 15;
const int j = u >> ubl;
if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
if (j != curj) {
curj = j;
npad = ((S.jC[j] + 7) >> 3) << 3;
jb = xsrc + (size_t)S.jrow[j] * HD;
if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
}
if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
uint64_t* bar = S.bars + BX_F + xs;
const uint32_t bytes = (uint32_t)npad * 512u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
++n;
};
#pragma unroll 1
for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs) {
if (gs == g1) gs = g0;
xissue(gs);
}
#if OKC_WDYN
#pragma unroll 1
for (;;) {
const int k = wdyn_read(S, dqx);
if (k < 0) break;
const int c0 = S.wD0[pb] + k * OKC_WDYND;
#pragma unroll 1
for (int gs = c0; gs < c0 + OKC_WDYND; ++gs) xissue(gs);
}
#endif
}
}""")
rep("""unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
int xs = 0, n = 0;
uint32_t xph = 0;""", """unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
int xs = 0, n = 0;
uint32_t xph = 0;
#if OKC_WDYN
int dqx = 0;
#endif""")
# consumers: static segments, then the claimed chunks
rep("""__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {""",
    """__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq, int& dqc) {""")
rep("""default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
}
gs += s1 - s0;
}
wgs_flush<PB>(p, S, pd);
}""", """default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
}
gs += s1 - s0;
}
#if OKC_WDYN
#pragma unroll 1
for (;;) {
const int k = wdyn_read(S, dqc);
if (k < 0) break;
const int c0 = S.wD0[PB] + k * OKC_WDYND;
const int u = c0 >> 4, s0 = c0 & 15, s1 = s0 + OKC_WDYND;
const int slot = OKC_WDYND == 16 ? -1 : (int)gridDim.x + (u - (S.wD0[PB] >> 4));
const int ntt = (S.jC[u >> UBL] + 7) >> 3;
switch (ntt) {
case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
}
if (pd.kind == 2 || pd.kind == 3) pd.kind = 4;   // dynamic segments: atom-last finish, no DF waits
}
#endif
wgs_flush<PB>(p, S, pd);
}""")
rep("""int seq = 0;
wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
DBG(2);
wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);""", """int seq = 0, dqc = 0;
wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq, dqc);
DBG(2);
wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq, dqc);""")
# flush: kind 4 = atom-last even in a DF phase
rep("""constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
if constexpr (DF) {""", """constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
if (DF && pd.kind != 4) {""")
# claim counter resets
rep("if (i0 < 2) p.ctr[i0] = 0;\n", "if (i0 < 2) { p.ctr[i0] = 0; p.ctr[WDYN_CTR + i0] = 0; }\n")
rep("    if (tid < 2) ctr[tid] = 0;\n", "    if (tid < 2) { ctr[tid] = 0; ctr[okc::WDYN_CTR + tid] = 0; }\n")
# python: the define follows the knob at prepare (precompile) and at run time
rep('''    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    return sfx''' if '''    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    return sfx''' in s else '''    return ("-DOKC_PRMTSC=1",) if prmt else ()


def prepare(weights):''', '''    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    if prmt and _X_WDYN:   # v314: the dynamic-tail WGS build
        sfx = sfx + ("-DOKC_WDYN=1",)
    return sfx


def prepare(weights):''')
rep('''    xe = _X__ext(tuple(_X__main_defines(xs["sfx"])) + xs["sfx"])''',
    '''    xsf = tuple(d for d in xs["sfx"] if d != "-DOKC_WDYN=1") + (("-DOKC_WDYN=1",) if _X_WDYN and xs["sfx"] else ())   # v314
    xe = _X__ext(tuple(_X__main_defines(xsf)) + xsf)''')
rep("_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))",
    "_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))\n_X_WDYN = bool(int(os.environ.get(\"MUSE_WDYN\", \"1\")))   # v314: XMOE dynamic phase tail (0: v310)")
rep('''    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]''', '''    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    if prmt and _X_WDYN:   # v314: compile (or reuse) the dynamic-tail build, not the plain one
        state["sfx"] = state["sfx"] + ("-DOKC_WDYN=1",)
    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]''')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
