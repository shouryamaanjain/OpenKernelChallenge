"""v127 = v124 + L2 warming of the pooler's first tiles by the o-proj kernel (T <= 32 sliding), with REAL loads.
H100 microbenchmarks (dev/l2/l2cap*.py, 132 CTAs, cold L2, then a TMA read of 8-32 MB): cp.async.bulk.prefetch.L2 and
prefetch.global.L2 (any size, paced or not, evict_last or not) leave the data mostly uncached (32 MB read 8.4-8.7 us vs
cold 10.0-11.5, warm 5.4); one 4-byte load per 32-byte sector or a TMA load of the bytes gives the full warm read
(5.4 us). So: the o-proj's side warp, before its PDL wait (the o-proj launches early and waits through the
latency-bound sliding attention), TMA-loads tiles [u0, u0 + k) of the pooler CTA b's partition into a 16 KB scratch
(evict_last), after spinning until `delay` ns past its start.
Knobs: MUSE_WK tiles per CTA (0 = off), MUSE_WD delay ns, MUSE_WFULL also on full layers."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v124.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v127.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v127"
WK, WD = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else ("16", "0")
src = open(SRC).read()


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


src = rep(src, """DEV void red_add4(float* p, float4 v) {""", """// L2 warming: TMA loads (into a scratch buffer, never read) of tiles [u0, u0 + k) of a target kernel's partition (U
// units over the grid) of this CTA, `bytes` of every `stride`, after spinning until `delay` ns past t0. Prefetch
// instructions do not stick in L2 (dev/l2/l2cap*.py); loads do. Returns whether loads were issued (wait on bar, phase 0).
struct L2W { const unsigned char* p; int U, stride, bytes, k, delay; };
DEV bool l2warm_issue(const L2W& f, unsigned long long t0, uint32_t scr, uint32_t bar) {
    if (!f.p || f.k <= 0) return false;
    const int u0 = (int)((long)f.U * blockIdx.x / gridDim.x), u1 = (int)((long)f.U * (blockIdx.x + 1) / gridDim.x);
    const int b = min(u1, u0 + f.k);
    if (b <= u0) return false;
    if (f.delay > 0) {
        unsigned long long t;
        do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t < t0 + (unsigned long long)f.delay);
    }
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(bar, (uint32_t)((b - u0) * f.bytes));
    for (int u = u0; u < b; u++)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     :: "r"(scr), "l"(f.p + (size_t)u * f.stride), "r"(f.bytes), "r"(bar), "l"(pol) : "memory");
    return true;
}
DEV void red_add4(float* p, float4 v) {""")

src = rep(src, """wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew) {""",
          """wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const __grid_constant__ L2W wm) {
    unsigned long long t_start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));""")
# scratch + its barrier after the flush area (allocated by the launcher when wm.k > 0)
src = rep(src, """    unsigned char* fl = (unsigned char*)(empty + S);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            // weight tiles issued before the dependency wait""", """    unsigned char* fl = (unsigned char*)(empty + S);
    unsigned char* wscr = fl + ((fl_bytes<TN>() + 127) & ~127);
    uint64_t* wbar = (uint64_t*)(wscr + 16384);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
        if (wm.k > 0) mbar_init(smem_u32(wbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            // weight tiles issued before the dependency wait""")
src = rep(src, """    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
        PDL_WAIT();
        for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane);
        return;
    }""", """    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
        bool warmed = false;
        if (lane == 0) warmed = l2warm_issue(wm, t_start, smem_u32(wscr), smem_u32(wbar));
        __syncwarp();
        PDL_WAIT();
        for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane);
        if (warmed) mbar_wait(smem_u32(wbar), 0);   // no bulk copy may target this CTA's smem after it exits
        return;
    }""")
src = rep(src, """static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew) {
    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + fl_bytes<TN>() + 1024;""", """static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew, const L2W& wm) {
    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + ((fl_bytes<TN>() + 127) & ~127) + 1024 + (wm.k > 0 ? 16384 + 64 : 0);""")
src = rep(src, """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);
}
void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew) {""", """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, wm);
}
void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor wb, int64_t wU, int64_t wstride, int64_t wbytes, int64_t wk, int64_t wd) {
    L2W wm;
    wm.p = (wb.numel() > 0 && wk > 0) ? (const unsigned char*)wb.data_ptr() : nullptr;
    wm.U = (int)wU; wm.stride = (int)wstride; wm.bytes = (int)wbytes; wm.k = wm.p ? (int)wk : 0; wm.delay = (int)wd;""")
for tn in ("if (TN == 8) wgemm_launch<8, 6>", "else if (TN == 16) wgemm_launch<16, 6>", "else if (TN == 24) wgemm_launch<24, 6>",
           "else wgemm_launch<32, 6>"):
    src = rep(src, tn + "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);",
              tn + "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, wm);")
src = rep(src, """void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);""",
          """void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor wb, int64_t wU, int64_t wstride, int64_t wbytes, int64_t wk, int64_t wd);""")
src = rep(src, """        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((_ODELAY << 16) if (T <= 8 and window) else 0))""",
          """        # the o-proj waits through the attention; it TMA-loads the pooler's first tiles into L2 meanwhile (sliding)
        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((_ODELAY << 16) if (T <= 8 and window) else 0),
                  st["pr_c"][0], _PR_U, 13312, 12416, _WK if (window or _WFULL) else 0, _WD)""")
src = rep(src, """        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)""",
          """        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, _NOZERO[0], 0, 0, 0, 0, 0)""")
src = rep(src, "_ODELAY = 0   #", f"""_WK = int(os.environ.get("MUSE_WK", "{WK}"))       # o-proj: pooler tiles per CTA warmed into L2 (T <= 32)
_WD = int(os.environ.get("MUSE_WD", "{WD}"))       # ... after this many ns
_WFULL = int(os.environ.get("MUSE_WFULL", "0"))   # ... on full layers too
_PR_U = ((D_EXPERT + 2 * N_EXPERTS) // 128) * (HIDDEN // 64)
_ODELAY = 0   #""")
src = re.sub(r'"muse_layer_v124(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
