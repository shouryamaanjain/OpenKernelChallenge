"""v126 = v124 + L2 prefetch of later weights inside DRAM-idle windows (T <= 32): the wgemm / wgemmc kernels get an
optional prefetch target (tile buffer, its kernel's unit count U and tile stride): CTA b issues
cp.async.bulk.prefetch.L2 for tiles [u0 + skip, u0 + skip + k) of the TARGET kernel's partition of CTA b (u0 = U b / 132),
from lane 0 of its side warp, before its PDL wait, after spinning until `delay` ns past its start.
Uses: (1) the o-proj (launched early, waits through the latency-bound sliding attention) prefetches the pooler's first
tiles; (2) the unpooler (its CTAs launch as moe CTAs exit) prefetches its own tiles beyond its smem ring.
Knobs (env): MUSE_PFK pooler tiles per CTA from the o-proj (0 = off), MUSE_PFD delay ns, MUSE_PFFULL also on full
layers, MUSE_UPFK unpooler self-prefetch tiles per CTA."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v124.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v126.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v126"
src = open(SRC).read()


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


# ---- device helper
src = rep(src, """DEV void red_add4(float* p, float4 v) {""", """// L2 prefetch of tiles [u0 + skip, u0 + skip + k) of a target kernel's partition (U units over the grid) of this CTA,
// after spinning until `delay` ns past t0 (globaltimer)
struct L2Pf { const unsigned char* p; int U, stride, skip, k, delay; };
DEV void l2pf_issue(const L2Pf& f, unsigned long long t0) {
    if (!f.p || f.k <= 0) return;
    if (f.delay > 0) {
        unsigned long long t;
        do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t < t0 + (unsigned long long)f.delay);
    }
    const int u0 = (int)((long)f.U * blockIdx.x / gridDim.x), u1 = (int)((long)f.U * (blockIdx.x + 1) / gridDim.x);
    const int a = min(u1, u0 + f.skip), b = min(u1, u0 + f.skip + f.k);
    for (int u = a; u < b; u++)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(f.p + (size_t)u * f.stride), "r"(f.stride) : "memory");
}
DEV void red_add4(float* p, float4 v) {""")

# ---- wgemm kernel: params + side-warp prefetch
src = rep(src, """wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew) {""",
          """wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const __grid_constant__ L2Pf pf) {
    unsigned long long t_start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));""")
src = rep(src, """    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
        PDL_WAIT();""", """    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
        if (lane == 0) l2pf_issue(pf, t_start);
        __syncwarp();
        PDL_WAIT();""")
src = rep(src, """static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew) {""", """static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew, const L2Pf& pf) {""")
src = rep(src, """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);
}
void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew) {""", """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, pf);
}
static L2Pf make_pf(torch::Tensor pfb, int64_t pfU, int64_t pfs, int64_t pfskip, int64_t pfk, int64_t pfd) {
    L2Pf f;
    f.p = (pfb.numel() > 0 && pfk > 0) ? (const unsigned char*)pfb.data_ptr() : nullptr;
    f.U = (int)pfU; f.stride = (int)pfs; f.skip = (int)pfskip; f.k = (int)pfk; f.delay = (int)pfd;
    return f;
}
void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor pfb, int64_t pfU, int64_t pfs, int64_t pfskip, int64_t pfk, int64_t pfd) {
    const L2Pf pf = make_pf(pfb, pfU, pfs, pfskip, pfk, pfd);""")
for tn in ("if (TN == 8) wgemm_launch<8, 6>", "else if (TN == 16) wgemm_launch<16, 6>", "else if (TN == 24) wgemm_launch<24, 6>",
           "else wgemm_launch<32, 6>"):
    src = rep(src, tn + "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);",
              tn + "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, pf);")

# ---- wgemmc kernel
src = rep(src, """              float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x) {""",
          """              float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
              const __grid_constant__ L2Pf pf) {
    unsigned long long t_start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));""")
src = rep(src, """    const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
    PDL_WAIT();""", """    const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
    if (lane == 0) l2pf_issue(pf, t_start);
    __syncwarp();
    PDL_WAIT();""")
src = rep(src, """                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x) {""",
          """                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, const L2Pf& pf) {""")
src = rep(src, """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);
}
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew) {""", """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, pf);
}
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor pfb, int64_t pfU, int64_t pfs, int64_t pfskip,
            int64_t pfk, int64_t pfd) {
    const L2Pf pf = make_pf(pfb, pfU, pfs, pfskip, pfk, pfd);""")
for tn in ("if (TN == 8) wgemmc_launch<8, 10>", "else if (TN == 16) wgemmc_launch<16, 10>", "else if (TN == 24) wgemmc_launch<24, 10>",
           "else wgemmc_launch<32, 10>"):
    src = rep(src, tn + "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);",
              tn + "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, pf);")

# ---- declarations
src = rep(src, """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);""",
          """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor pfb, int64_t pfU, int64_t pfs, int64_t pfskip, int64_t pfk, int64_t pfd);""")
src = rep(src, """void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);""",
          """void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor pfb, int64_t pfU, int64_t pfs, int64_t pfskip, int64_t pfk, int64_t pfd);""")

# ---- Python side: every wgemm / wgemmc call gets the prefetch arguments
calls = [m.start() for m in re.finditer(r"ext\.wgemmc?\(", src)]
print("wgemm(c) call sites:", len(calls))
src = rep(src, """        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((_ODELAY << 16) if (T <= 8 and window) else 0))""",
          """        pfk = _PFK if (window or _PFFULL) else 0
        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((_ODELAY << 16) if (T <= 8 and window) else 0),
                  st["pr_c"][0], _PR_U, 13312, 0, pfk, _PFD)""")
src = rep(src, """        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)""",
          """        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW, _NOZERO[0], 0, 0, 0, 0, 0)""")
src = rep(src, """        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)""",
          """        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, st["unpooler_t"], (nf // 128) * (D_EXPERT // 64), 16384,
                  _PREW, _UPFK, 0)""")
src = rep(src, """        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)""",
          """        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, st["unp_c"][0], (nf // 128) * (D_EXPERT // 64), 13312,
                   _PREW, _UPFK, 0)""")
left = [src[m.start():m.start() + 200] for m in re.finditer(r"ext\.wgemmc?\(", src)]
for l in left:
    assert "_PFK" in l or "_NOZERO[0], 0, 0, 0, 0, 0)" in l or "_UPFK" in l or "pfk" in l, l
src = rep(src, "_ODELAY = 0   #", """_PFK = int(os.environ.get("MUSE_PFK", "0"))       # o-proj: pooler tiles per CTA prefetched into L2 (T <= 32)
_PFD = int(os.environ.get("MUSE_PFD", "0"))       # ... after this many ns
_PFFULL = int(os.environ.get("MUSE_PFFULL", "0")) # ... on full layers too
_UPFK = int(os.environ.get("MUSE_UPFK", "0"))     # unpooler: own tiles per CTA prefetched into L2 beyond its ring
_PR_U = ((D_EXPERT + 2 * N_EXPERTS) // 128) * (HIDDEN // 64)
_ODELAY = 0   #""")
src = re.sub(r'"muse_layer_v124(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
