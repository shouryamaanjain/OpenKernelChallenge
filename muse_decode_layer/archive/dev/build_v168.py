"""v168 = v167 + FCU: at T <= 8 moe8's combine (moe8c) is folded into the unpooler wgemm. The unpooler's B tiles are built
by its consumer warps from moe8's fp32 route rows z: moe[t][k] = bf16(sum_s c[t][s] z[t*8+s][k] (1 + w[k])),
c = topw * rsqrt(mean_k (z gs2 (1 + w))^2 + 1e-8) * gs2 (moe8c's arithmetic). The per-route sums of squares need every
k: phase 1, the CTAs owning the row-block-0 units add their k-blocks' shares (atomics, fence, counter += k-blocks);
phase 2, every CTA (all resident: the grid is one CTA per SM and moe8 has completed at the PDL wait) polls the counter
until it reaches KC, then writes its stages' B tiles in the 128B-swizzled layout the x TMA would have written
(fence.proxy.async), and runs the k-loop as before (full[] then carries only the weight bytes). z, the sums and the
counter are carved out of st["ws0"] behind the attention counters, so bnd4 #2 re-zeroes them at the end of the layer.
Saves moe8c's kernel and one PDL hand-off on the d1 / v1 critical path. Knob _FCU (T <= 8 with moe8).
python build_v168.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v167.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v168.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v168"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


def krep(old, new):   # within wgemm_kernel's body only
    global s
    i = s.index("wgemm_kernel(const __grid_constant__ CUtensorMap xmap")
    j = s.index("static void make_map_rows(", i)
    body = s[i:j]
    assert body.count(old) == 1, (body.count(old), old[:160])
    s = s[:i] + body.replace(old, new) + s[j:]


# ---- kernel parameters
rep('''template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const unsigned char* __restrict__ wm_base, int wm_U, int wm_G, int wm_skip, int wm_n) {''',
    '''// FCU: the B operand built from moe8's per-route fp32 rows instead of loaded (z == nullptr: off)
struct FcuP {
    const float* z;      // [T * 8][4096] fp32 route rows (moe8's W2 sums, unscaled)
    const int* ids;      // [T, 8] global expert ids
    const int* ls;       // first local expert
    const float* topw;   // [T, 8] routing weights
    const float* pw;     // [4096] 1 + post-expert norm weight
    const float* gs2;    // [32] W2 global scales (x 128)
    float* css;          // [T * 8] per-route sums of squares (zero at rest)
    int* cnt;            // k-blocks whose share is in (zero at rest)
};
template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const unsigned char* __restrict__ wm_base, int wm_U, int wm_G, int wm_skip, int wm_n, FcuP fc) {''')
# ---- producer: no x TMA in combine mode (the consumers build B); full[] then expects only the weights
krep('''            const int nw0 = nw0_;
            for (int i = 0; i < nw0; i++) {
                if (pcap) {''', '''            const int nw0 = nw0_;
            const uint32_t xb = fc.z ? 0u : (uint32_t)(TN * 128);   // activation bytes per stage (FCU: built in place)
            for (int i = 0; i < nw0; i++) {
                if (pcap) {''')
krep('''                } else {
                    const uint32_t fb = smem_u32(&full[i]);
                    mbar_expect_tx(fb, ABYTES + TN * 128);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
                }
            }
            PDL_WAIT();''', '''                } else {
                    const uint32_t fb = smem_u32(&full[i]);
                    mbar_expect_tx(fb, ABYTES + xb);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
                }
            }
            PDL_WAIT();''')
krep('''            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }''', '''            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + xb);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            if (!fc.z)
                for (int i = 0; i < npre; i++) {
                    const int u = u0 + i, kc = u % KC;
                    tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
                }''')
# ---- consumers: the two phases, then the B tiles, before the k-loop
krep('''    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];''', '''    PDL_WAIT();
    if (fc.z) {   // FCU (T <= 8, every stage of this CTA resident: nu <= S, checked on the host)
        __shared__ float fcoef[8][8];
        const int ls = *fc.ls;
        // phase 1: the CTAs owning row-block-0 units add their k-blocks' share of each route's sum of squares
        const int ob = u0, oe = u1 < KC ? u1 : KC;
        if (oe > ob) {
            const int pr = tid >> 2, q = tid & 3, t = pr >> 3, sl = pr & 7;   // 64 (token, slot) pairs x 4 quarters
            int e = -1;
            if (t < T) { e = __ldg(fc.ids + t * 8 + sl) - ls; if (e < 0 || e >= 32) e = -1; }
            const float g2 = e >= 0 ? __ldg(fc.gs2 + e) : 0.f;
            for (int kc = ob; kc < oe; kc++) {
                float ss = 0.f;
                if (e >= 0) {
                    const float4* zr = reinterpret_cast<const float4*>(fc.z + (size_t)(t * 8 + sl) * 4096 + kc * 64 + q * 16);
                    const float4* wr = reinterpret_cast<const float4*>(fc.pw + kc * 64 + q * 16);
                    #pragma unroll
                    for (int k4 = 0; k4 < 4; k4++) {
                        const float4 a = __ldcg(zr + k4), w = __ldg(wr + k4);
                        const float v0 = a.x * w.x, v1 = a.y * w.y, v2 = a.z * w.z, v3 = a.w * w.w;
                        ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                    }
                    ss *= g2 * g2;
                }
                ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                if (q == 0 && e >= 0) atomicAdd(fc.css + t * 8 + sl, ss);
            }
            __threadfence();
            asm volatile("bar.sync 7, 256;" ::: "memory");
            if (tid == 0) atomicAdd(fc.cnt, oe - ob);
        }
        // phase 2: wait until every k-block's share is in, then the routes' coefficients
        if (tid == 0) {
            int v;
            for (;;) {
                asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fc.cnt) : "memory");
                if (v >= KC) break;
                __nanosleep(32);
            }
        }
        asm volatile("bar.sync 7, 256;" ::: "memory");
        if (tid < 64) {
            const int t = tid >> 3, sl = tid & 7;
            float cf = 0.f;
            if (t < T) {
                const int e = __ldg(fc.ids + t * 8 + sl) - ls;
                if (e >= 0 && e < 32)
                    cf = __ldg(fc.topw + t * 8 + sl) * rsqrtf(__ldcg(fc.css + t * 8 + sl) * (1.f / 4096.f) + 1e-8f) * __ldg(fc.gs2 + e);
            }
            fcoef[t][sl] = cf;
        }
        asm volatile("bar.sync 7, 256;" ::: "memory");
        // this CTA's B tiles: 16-byte chunk j of token row t of stage i at t * 128 + ((j ^ (t & 7)) << 4) (128B swizzle)
        for (int cidx = tid; cidx < nu * TN * 8; cidx += 256) {
            const int i = cidx / (TN * 8), r = cidx - i * (TN * 8), t = r >> 3, j = r & 7;
            const int kc = (u0 + i) % KC;
            float a8[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) a8[k] = 0.f;
            if (t < T) {
                #pragma unroll
                for (int sl = 0; sl < 8; sl++) {
                    const float cf = fcoef[t][sl];
                    if (cf != 0.f) {
                        const float4* zr = reinterpret_cast<const float4*>(fc.z + (size_t)(t * 8 + sl) * 4096 + kc * 64 + j * 8);
                        const float4 a = __ldcg(zr), b = __ldcg(zr + 1);
                        a8[0] += cf * a.x; a8[1] += cf * a.y; a8[2] += cf * a.z; a8[3] += cf * a.w;
                        a8[4] += cf * b.x; a8[5] += cf * b.y; a8[6] += cf * b.z; a8[7] += cf * b.w;
                    }
                }
                const float4 w0 = __ldg(reinterpret_cast<const float4*>(fc.pw + kc * 64 + j * 8));
                const float4 w1 = __ldg(reinterpret_cast<const float4*>(fc.pw + kc * 64 + j * 8) + 1);
                a8[0] *= w0.x; a8[1] *= w0.y; a8[2] *= w0.z; a8[3] *= w0.w;
                a8[4] *= w1.x; a8[5] *= w1.y; a8[6] *= w1.z; a8[7] *= w1.w;
            }
            __nv_bfloat162 h0 = __floats2bfloat162_rn(a8[0], a8[1]), h1 = __floats2bfloat162_rn(a8[2], a8[3]);
            __nv_bfloat162 h2 = __floats2bfloat162_rn(a8[4], a8[5]), h3 = __floats2bfloat162_rn(a8[6], a8[7]);
            const uint32_t dst = smem_u32(smem + i * STG + ABYTES + t * 128 + ((j ^ (t & 7)) << 4));
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(dst), "r"(*reinterpret_cast<uint32_t*>(&h0)),
                         "r"(*reinterpret_cast<uint32_t*>(&h1)), "r"(*reinterpret_cast<uint32_t*>(&h2)),
                         "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic stores -> wgmma's async-proxy reads
        asm volatile("bar.sync 7, 256;" ::: "memory");
    }
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];''')
# ---- launch: pass the FCU parameters (default off)
rep('''template <int TN, int S>
static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew, int grid = 132, const unsigned char* wm_base = nullptr, int wm_U = 0,
                         int wm_G = 0, int wm_skip = 0, int wm_n = 0) {''', '''template <int TN, int S>
static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew, int grid = 132, const unsigned char* wm_base = nullptr, int wm_U = 0,
                         int wm_G = 0, int wm_skip = 0, int wm_n = 0, FcuP fc = FcuP{}) {''')
rep('''    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
               wm_base, wm_U, wm_G, wm_skip, wm_n);''', '''    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
               wm_base, wm_U, wm_G, wm_skip, wm_n, fc);''')
# ---- host entry
rep('''void wgemmw(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_skip, int64_t wm_n) {''',
    '''// the T <= 8 unpooler with moe8's combine folded in (FCU): B from the route rows z; fcs = [T * 8] sums + counter
void wgemm_fc(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
              int64_t prew, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor pw,
              torch::Tensor gs2, torch::Tensor fcs) {
    float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
    int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
    int T = x.size(0), K = x.size(1);
    TORCH_CHECK(T <= 8 && K == 4096 && ((prew >> 24) & 0xff) == 0, "wgemm_fc: T <= 8, K = 4096, full grid");
    const int U = (int)(N / 128) * (K / 64);
    TORCH_CHECK((U + 131) / 132 <= 6, "wgemm_fc: every stage of a CTA must be resident");
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, 8);
    FcuP fc;
    fc.z = z.data_ptr<float>(); fc.ids = ids.data_ptr<int>(); fc.ls = ls.data_ptr<int>(); fc.topw = topw.data_ptr<float>();
    fc.pw = pw.data_ptr<float>(); fc.gs2 = gs2.data_ptr<float>(); fc.css = fcs.data_ptr<float>();
    fc.cnt = reinterpret_cast<int*>(fcs.data_ptr<float>() + T * 8);
    wgemm_launch<8, 6>(xm, (const unsigned char*)wpk.data_ptr(), out0.data_ptr<float>(), out1.data_ptr<float>(), T, (int)N, K,
                       (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, 0, 0, 0, 0, fc);
}

void wgemmw(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_skip, int64_t wm_n) {''')
rep('''void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);''',
    '''void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);
void wgemm_fc(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
              int64_t prew, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor pw,
              torch::Tensor gs2, torch::Tensor fcs);''')
rep('''functions=["wgemmc", "wgemm", "wgemmw",''', '''functions=["wgemmc", "wgemm", "wgemm_fc", "wgemmw",''')
# ---- python: ws0 room for z rows + sums + counter; the T <= 8 moe8 path without moe8c
rep('''    st["ws0"] = torch.zeros(GEMV_MAX_T * QKV_N + 65536, device=dev, dtype=torch.float32)''',
    '''    st["ws0"] = torch.zeros(GEMV_MAX_T * QKV_N + 65536 + 8 * 8 * 4096 + 1024, device=dev, dtype=torch.float32)   # + FCU rows''')
rep('''        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        counter = ws0[:nctr].view(torch.int32)
        assert _BND4_SMALL''', '''        nz = nctr + (-nctr) % 4
        fcu = _FCU and _MOE8 and T <= 8 and T <= _MOE8_MAXT and not (T == 1 and _MOE8_FUSE2)
        nz0 = nz
        if fcu:   # z rows, the per-route sums and the counter behind the attention counters: bnd4 #2 re-zeroes them
            nz0 = nz + (-nz) % 64
            nz = nz0 + T * 8 * 4096 + 64
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        counter = ws0[:nctr].view(torch.int32)
        fz = ws0[nz0:nz0 + T * 8 * 4096].view(T * 8, 4096) if fcu else None
        fcs = ws0[nz0 + T * 8 * 4096:nz] if fcu else None
        assert _BND4_SMALL''')
rep('''          if _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts)
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"])''',
    '''          if _MOE8 and T <= _MOE8_MAXT and fz is not None:   # FCU: the unpooler builds its B from the route rows
            _moe8_mod().moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], fz, st["mgrid"] | (_M8CAP << 16),
                                 _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts)
          elif _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts)
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"])''')
rep('''        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)''',
    '''        if fz is not None:
            ext.wgemm_fc(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW,
                         fz, ids, data["local_start"], wts, st["post_w32"], st["mgs2"], fcs)
        else:
            ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)''')
rep('''        mom1 = mom2 = mbar = None
        qkv_bf = _gemm(st, "qkv",''', '''        mom1 = mom2 = mbar = None
        fz = fcs = None
        qkv_bf = _gemm(st, "qkv",''')
rep("\n_PCAP = ", "\n_FCU = int(os.environ.get(\"MUSE_FCU\", \"0\"))   # T <= 8 with moe8: its combine folded into the unpooler (no moe8c)\n_PCAP = ")
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
