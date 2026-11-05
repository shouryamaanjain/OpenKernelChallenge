"""MPPF for the decode layer (on sub_final62c.py): after moeprep's routing, the LAST routing warp to finish rebuilds
the T 2-16 A path's phase-0 plan (its build_order ranking: key (count << 5) | (31 - local), MPASS pass expansion for
T > 8, two-group split, first unit a0 = b * lim / G of CTA b) and issues fire-and-forget cp.async.bulk.prefetch.L2 of
each A-path CTA's first K W13 units (36 KB each, the A path's own addresses). The weights then stream during
moeprep's tail and the A path's start-up instead of after its first TMA. Hint only: outputs are unchanged.
Knob: _MPPF = K (MUSE_MPPF, default 0 = off; e.g. 2 or 3). Only 2 <= T <= 16 on the A path (not moe8 / xmoe).
usage: python tools/patch_layer_mppf.py in.py out.py"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:90], s.count(old))
    s = s.replace(old, new)


# 1. kernel signature
rep("const int* __restrict__ rcnt, int* __restrict__ rflag, int rtarget) {\n__shared__ float sh[32];\n",
    "const int* __restrict__ rcnt, int* __restrict__ rflag, int rtarget, const unsigned char* __restrict__ pfw1,\n"
    "const int* __restrict__ pfls, int* __restrict__ pfctr, int pfcfg) {\n__shared__ float sh[32];\n"
    "__shared__ int pfcnt[32], pfo[32];\n__shared__ unsigned char pfv[64];\n")
# 2. the planner: after the routing warp's ids / wts (pass 1)
old_end = """if (pass == 1 && (clear & 8)) {
__threadfence();
__syncwarp();
if (lane == 0) atomicAdd(rflag, 1);
}
}
}
void moeprep(torch::Tensor p, int64_t ldp"""
new_end = """if (pass == 1 && (clear & 8)) {
__threadfence();
__syncwarp();
if (lane == 0) atomicAdd(rflag, 1);
}
if (pass == 1 && (pfcfg & 15)) {
// MPPF (muse_moe_w4a16 session): the last routing warp rebuilds the A path's phase-0 plan and prefetches every
// A-path CTA's first K W13 units into L2 (fire and forget: no completion waited on, outputs unchanged)
__threadfence();
__syncwarp();
int last = 0;
if (lane == 0) last = atomicAdd(pfctr, 1) == T - 1;
last = __shfl_sync(0xffffffffu, last, 0);
if (last) {
__threadfence();
if (lane == 0) *pfctr = 0;
const int ls = *pfls;
pfcnt[lane] = 0;
__syncwarp();
for (int i = lane; i < T * 8; i += 32) {
const int l = __ldcg(ids + i) - ls;
if (l >= 0 && l < 32) atomicAdd(&pfcnt[l], 1);
}
__syncwarp();
const int n = pfcnt[lane];
const int key = (n << 5) | (31 - lane);
int rank = 0;
#pragma unroll 8
for (int k = 0; k < 32; k++) rank += __shfl_sync(0xffffffffu, key, k) > key;
const int n_active = __popc(__ballot_sync(0xffffffffu, n > 0));
if (n > 0) pfo[rank] = lane;
__syncwarp();
int n_a;
if (pfcfg & 16) {
const int ve = lane < n_active ? pfo[lane] : 0;
const int vp = lane < n_active ? (pfcnt[ve] + 7) >> 3 : 0;
int vinc = vp;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int t2 = __shfl_up_sync(0xffffffffu, vinc, d); if (lane >= d) vinc += t2; }
for (int q = 0; q < vp; q++) pfv[vinc - vp + q] = (unsigned char)ve;
n_a = __shfl_sync(0xffffffffu, vinc, 31);
} else {
if (lane < n_active) pfv[lane] = (unsigned char)pfo[lane];
n_a = n_active;
}
__syncwarp();
const int K = pfcfg & 15, G = (pfcfg >> 8) & 255, dq = (pfcfg >> 16) & 255;
const int nAll = n_a * 512, D = min(nAll / 4, dq * G), nA = nAll - D, P = (n_a + 1) / 2 * 512;
const int lim = (n_a >= 2 && P < nA) ? P : nA;
for (int b = lane; b < G; b += 32) {
const int a0 = b * lim / G, a1 = (b + 1) * lim / G;
for (int k = 0; k < K; k++) {
if (a0 + k >= a1) break;
const int u = a0 + k;
const unsigned char* src = pfw1 + ((size_t)pfv[u >> 9] * 512 + (u & 511)) * 36864;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(36864) : "memory");
}
}
}
}
}
}
void moeprep(torch::Tensor p, int64_t ldp"""
rep(old_end, new_end)
# 3. the wrapper (definition) and its launch
rep("""torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
torch::Tensor rfl, int64_t rtarget) {""", """torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
torch::Tensor rfl, int64_t rtarget, torch::Tensor pfw1, torch::Tensor pfls, torch::Tensor pfctr, int64_t pfcfg) {""")
rep("""(const int*)rf, rf ? rf + 1 : nullptr, (int)rtarget);
}""", """(const int*)rf, rf ? rf + 1 : nullptr, (int)rtarget, pfcfg ? (const unsigned char*)pfw1.data_ptr() : nullptr,
pfcfg ? pfls.data_ptr<int>() : nullptr, pfcfg ? pfctr.data_ptr<int>() : nullptr, (int)pfcfg);
}""")
# 4. the declaration
rep("""             torch::Tensor rfl, int64_t rtarget);
void wgemm(""", """             torch::Tensor rfl, int64_t rtarget, torch::Tensor pfw1, torch::Tensor pfls, torch::Tensor pfctr, int64_t pfcfg);
void wgemm(""")
# 5. prepare: the planner's counter
rep("""    st["nozi"] = torch.zeros(0, device=dev, dtype=torch.int32)
""", """    st["nozi"] = torch.zeros(0, device=dev, dtype=torch.int32)
    st["mppfc"] = torch.zeros(4, device=dev, dtype=torch.int32)  # MPPF: last-routing-warp counter (self-resetting)
""")
# 6. knob + config helper
rep("""_MOEDQ1PC = 1
""", """_MOEDQ1PC = 1
_MPPF = int(os.environ.get("MUSE_MPPF", "0"))  # moeprep L2 prefetch of each A-path CTA's first K W13 units (0 = off)


def _mppf_cfg(T, st):
    if not _MPPF or not (2 <= T <= 16) or (_MOE8 and T <= _MOE8_MAXT) or (_XMOE and "xmoe" in st and T >= _XMOE_MINT):
        return 0
    return (_MPPF & 15) | (16 if T > 8 else 0) | ((int(st["mgrid"]) & 255) << 8) | (((_MOERR >> 8) & 255) << 16)
""")
# 7. call sites
rep("""(8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132)""",
    """(8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132, st["mw1"], data["local_start"], st["mppfc"], _mppf_cfg(T, st))""")
rep("""1 | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0)""",
    """1 | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0, st["nozi"], st["nozi"], st["nozi"], 0)""")
rep("""(0 if _MPDRY32 else 4) | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0)""",
    """(0 if _MPDRY32 else 4) | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0, st["nozi"], st["nozi"], st["nozi"], 0)""")
open(dst, 'w').write(s)
print('wrote', dst)
