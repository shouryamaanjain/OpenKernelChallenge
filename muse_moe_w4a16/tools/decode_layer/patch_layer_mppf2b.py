"""MPPF2b for the decode layer (v2: tagged ids, no fences / atomics in moeprep) (on muse_decode_layer/sub_final62c.py; writes a NEW file, never edits theirs).

The T 2-16 A path (muse_layer_v287_moe, DBG_NOW b8 / b16 builds) is launched by PDL while moeprep is still running. With
MPPF2 one warp per A-path CTA, BEFORE its griddepcontrol.wait, waits (bounded) for moeprep's "ids of this call are
written" flag, rebuilds this CTA's first phase-0 units exactly as build_order's early path does (counts per local
expert, (count << 5) | (31 - e) ranking, MPASS 8-column passes, two-group split, a0 = b * lim / G), and issues
cp.async.bulk.prefetch.L2 for its first K W13 units (36 KB each, 132 SMs in parallel). The real TMA loads after the
wait then hit L2. Pure hint: no output depends on it (MoE-only bitwise check).

Generation safety: the flag value is the A path's call index + 1. The call index is C_GEN / G (ctrl[512], to which every
A-path CTA adds 1 at its very end: exact at moeprep time, and robust to late-starting CTAs of the same call). moeprep's
last routing warp (self-resetting arrival counter ctrl[1000]) publishes ctrl[1001] = C_GEN / G + 1 with st.release
after all T routing warps wrote ids; an A-path CTA accepts only that exact value, so a flag left by an earlier call or
replay never matches. On timeout (MPPF2_SPIN polls) the CTA falls through to the normal path.

Knobs: _MPPF2 = K (MUSE_MPPF2, default 0 = off: every build and launch byte-identical to the input file), K = units
per CTA (1 or 2). MUSE_MPPF2_STAT=1 adds hit / timeout / plan-match counters at ctrl[1003..1007] (diagnostic builds).
usage: python tools/patch_layer_mppf2.py in.py out.py"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:100], s.count(old))
    s = s.replace(old, new)


# ---------------------------------------------------------------- moeprep (ext module)
rep("const int* __restrict__ rcnt, int* __restrict__ rflag, int rtarget) {\n__shared__ float sh[32];\n",
    "const int* __restrict__ rcnt, int* __restrict__ rflag, int rtarget, int* __restrict__ pfctl, int pfcfg) {\n"
    "__shared__ float sh[32];\n")
rep("""float bi[8];
#pragma unroll
for (int k = 0; k < 8; k++) bi[k] = __ldg(bias + k * 32 + lane);
""", """float bi[8];
#pragma unroll
for (int k = 0; k < 8; k++) bi[k] = __ldg(bias + k * 32 + lane);
// MPPF2b (muse_moe_w4a16 session): generation tag = the T 2-16 A path's call index + 1 (C_GEN = ctrl[512], +1 per A-path
// CTA at its end; G = pfcfg & 255), read here, before the PDL wait, off the critical path
const unsigned pftag = pfcfg ? ((unsigned)__ldcg(pfctl + 512) / (unsigned)(pfcfg & 255) + 1u) & 0xFFFFFFu : 0u;
""")
rep("""if (pass == 1 && lane < 8) {
ids[gw * 8 + lane] = e;
""", """if (pass == 1 && lane < 8) {
ids[gw * 8 + lane] = e;
// MPPF2b: tagged copy (tag << 8 | expert) for the A path's pre-wait prefetch; the word is its own flag (no fence)
if (pfcfg) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(pfctl + 768 + gw * 8 + lane), "r"((pftag << 8) | (unsigned)e) : "memory");
""")
rep("""torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
torch::Tensor rfl, int64_t rtarget) {
TORCH_CHECK(!(clear & 8) || (route && rfl.numel() >= 2), "moeprep early routing: flags");""",
    """torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
torch::Tensor rfl, int64_t rtarget, torch::Tensor pfctl, int64_t pfcfg) {
TORCH_CHECK(!(clear & 8) || (route && rfl.numel() >= 2), "moeprep early routing: flags");
TORCH_CHECK(!pfcfg || (route && (pfcfg & 255) > 0 && pfctl.numel() >= 1024 && T <= 16), "moeprep MPPF2: ctrl / grid / T");""")
rep("""(const int*)rf, rf ? rf + 1 : nullptr, (int)rtarget);
}""", """(const int*)rf, rf ? rf + 1 : nullptr, (int)rtarget, pfcfg ? pfctl.data_ptr<int>() : nullptr, (int)pfcfg);
}""")
rep("""             torch::Tensor rfl, int64_t rtarget);
void wgemm(""", """             torch::Tensor rfl, int64_t rtarget, torch::Tensor pfctl, int64_t pfcfg);
void wgemm(""")

# ---------------------------------------------------------------- A path (MOE_SRC)
rep("""__device__ void build_order(Sched& S, int lane, const Params& p, uint32_t ring_s, uint32_t bars_s) {
""", """#ifdef MPPF2_STAT
__shared__ int mppf2_pred;
#endif
__device__ void build_order(Sched& S, int lane, const Params& p, uint32_t ring_s, uint32_t bars_s) {
""")
rep("""#ifdef MPASS
const int e = S.vord[a0 / NMm], mt = a0 % NMm;
#else
const int e = S.order[a0 / NMm], mt = a0 % NMm;
#endif
mbar_expect_tx(bars_s, STAGE);
""", """#ifdef MPASS
const int e = S.vord[a0 / NMm], mt = a0 % NMm;
#else
const int e = S.order[a0 / NMm], mt = a0 % NMm;
#endif
#ifdef MPPF2_STAT
atomicAdd(p.ctrl + (mppf2_pred == e * NMT1 + mt ? 1006 : 1007), 1);
#endif
mbar_expect_tx(bars_s, STAGE);
""")
rep("""__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,
""", """#ifdef MPPF2
#if defined(LPOOL) || defined(A16S) || defined(A16C) || defined(MOE_NOEARLY) || defined(WGATE) || defined(NOGRP2) || !defined(DBG_NOW)
#error "MPPF2 mirrors build_order's early-unit plan of the DBG_NOW builds (no LPOOL / A16 / WGATE / NOGRP2)"
#endif
#ifndef MPPF2_SPIN
#define MPPF2_SPIN 24
#endif
static_assert(C_GEN == 512, "MPPF2: moeprep reads the A path's call counter at ctrl[512]");
static_assert(NEXP == 32, "MPPF2: one lane per local expert");
// MPPF2 (muse_moe_w4a16 session): see tools/patch_layer_mppf2.py. One warp, before the PDL wait.
__device__ __forceinline__ void mppf2_pre(const Params& p, int lstart, int lane) {
int pred = -1;
if (!p.rr) {
const int npairs = p.M * TOPK;
unsigned want;
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(want) : "l"(p.ctrl + C_GEN) : "memory");
want = (want / gridDim.x + 1u) & 0xFFFFFFu;
bool ok = false;
int it = 0;
int lev[4];
if (npairs <= 128) {
#pragma unroll 1
for (; it < MPPF2_SPIN; it++) {
bool mine = true;
#pragma unroll
for (int u = 0; u < 4; u++) {
const int i = lane + 32 * u;
lev[u] = -1;
if (i < npairs) {
unsigned v;
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.ctrl + 768 + i) : "memory");
mine = mine && (v >> 8) == want;
lev[u] = (int)(v & 255u) - lstart;
}
}
if (__all_sync(FULL, mine)) { ok = true; break; }
__nanosleep(64);
}
}
#ifdef MPPF2_STAT
if (lane == 0) atomicAdd(p.ctrl + (ok ? (it == 0 ? 1003 : 1004) : 1005), 1);
#endif
if (ok) {
int n = 0;
#pragma unroll
for (int u = 0; u < 4; u++) {
const int le = lev[u];
unsigned m = __ballot_sync(FULL, (unsigned)le < (unsigned)NEXP);
#pragma unroll
for (int bt = 0; bt < 5; bt++) {
const unsigned bb = __ballot_sync(FULL, (le >> bt) & 1);
m &= ((lane >> bt) & 1) ? bb : ~bb;
}
n += __popc(m);
}
const int key = (n << 5) | (31 - lane);
int rank = 0;
#pragma unroll 8
for (int k = 0; k < 32; k++) rank += __shfl_sync(FULL, key, k) > key;
const int n_active = __popc(__ballot_sync(FULL, n > 0));
int ord = 0;
#pragma unroll 8
for (int k = 0; k < 32; k++) ord = __shfl_sync(FULL, rank, k) == lane ? k : ord;
#ifdef MPASS
const int ve = lane < n_active ? ord : 0;
const int cv = __shfl_sync(FULL, n, ve);
const int vp = lane < n_active ? (cv + 7) >> 3 : 0;
int vinc = vp;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int t = __shfl_up_sync(FULL, vinc, d);
if (lane >= d) vinc += t;
}
const int n_a = __shfl_sync(FULL, vinc, 31);
#else
const int n_a = n_active;
#endif
const int G = gridDim.x, b = blockIdx.x;
const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
const int P = (n_a + 1) / 2 * NMT1;
const bool two = n_a >= 2 && P < nA;
const int cL = acost(two ? P : nA, 0);
const int a0 = aunit(b * cL / G, 0), a1 = aunit((b + 1) * cL / G, 0);
#pragma unroll 1
for (int k = 0; k < MPPF2; k++) {
const int u = a0 + k;
if (u >= a1) break;
const int j = u / NMT1, mt = u % NMT1;
#ifdef MPASS
const unsigned lm = __ballot_sync(FULL, vp > 0 && j >= vinc - vp && j < vinc);
const int e = __shfl_sync(FULL, ord, __ffs(lm) - 1);
#else
const int e = __shfl_sync(FULL, ord, j);
#endif
if (k == 0) pred = e * NMT1 + mt;
if (lane == 0)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p.w1 + ((size_t)e * NMT1 + mt) * STAGE), "r"(STAGE) : "memory");
}
}
}
#ifdef MPPF2_STAT
if (lane == 0) mppf2_pred = pred;
#endif
(void)pred;
}
#endif
__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,
""")
rep("""const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
const int lstart = __ldg(p.ls_ptr);
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#ifdef IDS8
""", """const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
const int lstart = __ldg(p.ls_ptr);
#ifdef MPPF2
if (warp == NTHREADS / 32 - 1) mppf2_pre(p, lstart, lane);
#endif
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#ifdef IDS8
""")

# ---------------------------------------------------------------- Python: knob, build flags, call sites
rep("""_MOEDQ1PC = 1
""", """_MOEDQ1PC = 1
_MPPF2 = int(os.environ.get("MUSE_MPPF2", "0"))  # muse_moe_w4a16 MPPF2: A-path CTAs L2-prefetch their first K W13 units before the PDL wait (0 = off)
_MPPF2_STAT = int(os.environ.get("MUSE_MPPF2_STAT", "0"))  # diagnostic counters at mctrl[1003..1007]


def _mppf2_cfg(T, st):
    # nonzero exactly when the A path runs with an MPPF2 build (b 8 / 16, DBG_NOW): moeprep then publishes the flag
    if not _MPPF2 or not (2 <= T <= 16) or not _MOEBK or (_MOE8 and T <= _MOE8_MAXT) or (_XMOE and "xmoe" in st and T >= _XMOE_MINT):
        return 0
    if "-DDBG_NOW" not in _moe_flags0(_moe_bk(T), _MOEV):
        return 0
    return int(st["mgrid"]) & 255
""")
rep("""    if (x & 256) and b == 8 and "-DDBG_NOW" in f:
        f = f + ["-DMOENEW"]  # muse_moe_w4a16 PACKSC port (bitwise identical)
    return f
""", """    if (x & 256) and b == 8 and "-DDBG_NOW" in f:
        f = f + ["-DMOENEW"]  # muse_moe_w4a16 PACKSC port (bitwise identical)
    if _MPPF2 and b in (8, 16) and "-DDBG_NOW" in f:
        f = f + ["-DMPPF2=%d" % _MPPF2] + (["-DMPPF2_STAT"] if _MPPF2_STAT else [])
    return f
""")
rep("""(8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132)""",
    """(8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132, st["mctrl"], _mppf2_cfg(T, st))""")
rep("""1 | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0)""",
    """1 | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0, st["nozi"], 0)""")
rep("""(0 if _MPDRY32 else 4) | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0)""",
    """(0 if _MPDRY32 else 4) | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0, st["nozi"], 0)""")
# own JIT module names: the changed sources must not overwrite the decode session's cached builds of the same name
rep('load_inline("muse_layer_v384z62c", ', 'load_inline("muse_layer_v384z62c_m2b", ')
rep('load_inline("muse_layer_v287_moe" + ', 'load_inline("muse_layer_v287m2b_moe" + ')
open(dst, 'w').write(s)
print('wrote', dst)
