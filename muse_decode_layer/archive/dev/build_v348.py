"""v348 = v347 + MFIN (keell0renz moe-fin, public Apache-2.0): the XMOE final pass runs inside the MoE kernel, each token as
soon as its local experts' phase-B units are counted (per-expert completion counters, two launch parities zeroed at the
next launch's start), no grid barrier, no lfin kernel. Knob _XMFIN (define OKC_MFIN; then LFIN is off for the XMOE).
usage: python dev/build_v348.py sub_v347.py sub_v348.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()
i0 = s.index("_X_CUDA_SRC = r'''")
i1 = s.index("'''", i0 + 20)
cu = s[i0:i1]


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


# E1 Params
cu = rep(cu, "int* xready;\nint* doneAs;\n", "int* xready;\nint* doneAs;\nint* mfl;\n")
# E2 defines + flag region helpers (after the WGS stage constants; Smem is defined above)
cu = rep(cu, "constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;\n",
         """constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;
#ifndef OKC_MFIN
#define OKC_MFIN 0
#endif
constexpr int MF_CE = 0, MF_EXIT = 64, MF_XR = 128, MF_XRS = 96, MF_DA = 384, MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "MFIN flag region");
__device__ __forceinline__ int mf_gen(const Smem& S) {
int v;
asm volatile("ld.volatile.shared.s32 %0, [%1];\\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
return v;
}
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) { return p.xready + (OKC_MFIN ? mf_gen(S) * MF_XRS : 0); }
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) { return p.doneAs + (OKC_MFIN ? mf_gen(S) * (JMAX * 16) : 0); }
""")
# E3 parity-indexed hand-off flags
cu = rep(cu, "if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }",
         "if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }")
cu = rep(cu, "if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }",
         "if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }")
cu = rep(cu, 'asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");',
         'asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(mf_xr(p, S) + jj), "r"(e - q) : "memory");')
cu = rep(cu, 'if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");',
         'if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");', cnt=2)
# E4 wgs_flush: phase-B whole units (kind 4) count their expert; split-unit finishers too
cu = rep(cu, """if (pd.kind == 1) {
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
pd.kind = 0;
return;
}""", """if (pd.kind == 1) {
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
pd.kind = 0;
return;
}
#if OKC_MFIN
if (pd.kind == 4) {
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
pd.kind = 0;
return;
}
#endif""")
cu = rep(cu, """if (wt == 0) *fc = 0;
if (!PB) {""", """if (wt == 0) *fc = 0;
#if OKC_MFIN
if (PB) {
asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
}
#endif
if (!PB) {""")
# E5 wgs_seg: whole phase-B units defer their expert count like phase A defers doneAs
cu = rep(cu, "if (!PB) pd = WgsPend{1, u, -1, 0};\n", "if (!PB) pd = WgsPend{1, u, -1, 0};\n#if OKC_MFIN\nelse pd = WgsPend{4, u, -1, 0};\n#endif\n")
# E6 launch parity
cu = rep(cu, "const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);\nS.gen = gen;\n",
         "#if OKC_MFIN\nconst int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;\n"
         "#else\nconst int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);\n#endif\nS.gen = gen;\n")
# E7 zero the other parity's flags at the start (the previous launch is over)
cu = rep(cu, """{
float* other = (S.gen & 1) ? p.ss : p.ss1;
for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
}""", """#if OKC_MFIN
{
const int o = 1 - S.gen;
for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
else if (i < 32 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
else p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
}
}
#else
{
float* other = (S.gen & 1) ? p.ss : p.ss1;
for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
}
#endif""")
# E8 no grid barrier / end zeroing under MFIN
cu = rep(cu, """CTA_SYNC();
if (tid == 0) {
int* bc = p.ctr + 4 + (S.gen & 1);
__threadfence();
const int old = atomicAdd(bc, 1);
if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
}
CTA_SYNC();
DBG(4);
{
const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
if (i0 < 2) p.ctr[i0] = 0;
for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
}""", """#if !OKC_MFIN
CTA_SYNC();
if (tid == 0) {
int* bc = p.ctr + 4 + (S.gen & 1);
__threadfence();
const int old = atomicAdd(bc, 1);
if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
}
CTA_SYNC();
DBG(4);
{
const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
if (i0 < 2) p.ctr[i0] = 0;
for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
}
#endif""")
# E9 final pass: wait for the token's experts; bf16 ybuf reads (YBF)
cu = rep(cu, """for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
int qv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
float ps[8];""", """for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
#if OKC_MFIN
if (tid < 8) {
if (S.pos[tk * 8 + tid] >= 0) {
const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];
const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
for (int n = 0; ld_acquire(cp) < target && n < 4000000; ++n) { }
}
}
CTA_SYNC();
#endif
int qv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
float ps[8];""")
YREAD = """#if OKC_YBF
const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid);
const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
#else
const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif
"""
cu = rep(cu, """if (qv[sl] >= 0) {
const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
const float4 a = __ldcg(src), b = __ldcg(src + 1);
ps[sl] =""", "if (qv[sl] >= 0) {\n" + YREAD + "ps[sl] =")
cu = rep(cu, """const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
const float4 a = __ldcg(src), b = __ldcg(src + 1);
""", "const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);\n" + YREAD)
# E10 host: flag region in scratch[0]
cu = rep(cu, """p.xready = ib + 8 + 512;
p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;""",
         """p.xready = ib + 8 + 512;
p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
p.mfl = ib + 8 + 1024 + okc::EMAX;
#if OKC_MFIN
TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + okc::EMAX + okc::MF_INTS), "MFIN needs the flag region in scratch[0]");
p.xready = p.mfl + okc::MF_XR;
p.doneAs = p.mfl + okc::MF_DA;
#endif""")
cu = rep(cu, 'TORCH_CHECK(p.lfin, "OKC_YBF: bf16 ybuf is read by lfin only");',
         'TORCH_CHECK(p.lfin || OKC_MFIN, "OKC_YBF: bf16 ybuf is read by lfin or the MFIN final pass");')
s = s[:i0] + cu + s[i1:]
# Python
s = rep(s, """    return [torch.zeros(8 + 1024 + _X_EMAX, dtype=torch.int32, device=dev),""",
        """    return [torch.zeros(8 + 1024 + _X_EMAX + 4096, dtype=torch.int32, device=dev),   # v348: + the MFIN flag region""")
s = rep(s, """_X_PRE = ()   # v347 probes""", """_XMFIN = int(os.environ.get("MUSE_XMFIN", "1"))   # v348: in-kernel MoE final (no lfin kernel)
_X_PRE = ()   # v347 probes""")
s = rep(s, """    d += (("-DOKC_WGSWPR=1",) if _XWPR else ()) + (("-DOKC_YBF=1",) if (_XYBF and _XLFIN) else ())""",
        """    d += (("-DOKC_WGSWPR=1",) if _XWPR else ()) + (("-DOKC_YBF=1",) if (_XYBF and (_XLFIN or _XMFIN)) else ())
    d += (("-DOKC_MFIN=1",) if _XMFIN else ())""")
s = rep(s, """    scr = xs["scratch"] + [xs["dbg0"], xs["posg"]] if _XLFIN else xs["scratch"]   # v300: 5 tensors = LFIN on""",
        """    lf = _XLFIN and not _XMFIN   # v348: MFIN finishes inside the MoE kernel
    scr = xs["scratch"] + [xs["dbg0"], xs["posg"]] if lf else xs["scratch"]   # v300: 5 tensors = LFIN on""")
s = rep(s, """        if _XLFIN:
            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0)""", """        if lf:
            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0)""")
s = rep(s, "# Copyright 2026 team keell0renz (Bohdan Agarkov); their file builds on the alygg77 kernel above.\n",
        "# Copyright 2026 team keell0renz (Bohdan Agarkov); their file builds on the alygg77 kernel above. v347 (bf16 ybuf) and\n"
        "# v348 (MFIN: in-kernel final pass on per-expert completion counters, launch parity) follow the same repository.\n")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
