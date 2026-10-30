# v278 = v277 + unpooler-tail boundary (knob _UTB, default 1): at T <= 8 the unpooler GEMV (wgemm / wgemmz) finishes the final
# residual boundary (bnd4 #2 / bnd4z) itself. T = 1 (z-mode): the last CTA to finish combines the 8 route rows of Y with the
# route coefficients, forms the moments, writes s2 / hid for all 8192 features and zeroes Y / ss / moe8's rows and the
# counter workspace (bnd4z's exact math). 2 <= T <= 8: every CTA counts itself done; after the count (end-of-kernel
# barrier, nothing streaming) CTA t < T does token t from the fp32 f accumulator (zeroed after reading, bnd4's disc 2).
# Removes the bnd4 #2 kernel + one PDL boundary at d1 (3.1 us after the unpooler's exit) and v1 (3.3 us).
# usage: python build_v278.py sub_v277.py sub_v278.py
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:200])
    s = s.replace(old, new)


TAIL = r'''
// ---- v278 unpooler-tail boundary (T <= 8): bnd4 #2 / bnd4z inside the unpooler GEMV ----
struct UtbArgs {
    int* cnt; const float* s; const float* alpha; const float* beta; const float* gnext; const float* gb;
    float* s_out; __nv_bfloat16* h_out; float4* zp; int zn4; float eps_b, eps_s; const float* wts; int on;
};
static const UtbArgs UTB_NONE = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0.f, 0.f, nullptr, 0};
DEV void utb_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
// one token's boundary by 256 threads (32 features each): bv = b row (gb applied), s row, moments, s_out / h_out
DEV void utb_token(const UtbArgs& a, const float* bv, int t, int e, float* red, int tid) {
    float al[32], be[32], sv[32];
    #pragma unroll
    for (int q = 0; q < 8; q++) {
        *(float4*)&al[4 * q] = __ldg((const float4*)(a.alpha + e + 4 * q));
        *(float4*)&be[4 * q] = __ldg((const float4*)(a.beta + e + 4 * q));
        *(float4*)&sv[4 * q] = __ldcg((const float4*)(a.s + (size_t)t * 8192 + e + 4 * q));
    }
    float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
    #pragma unroll
    for (int k = 0; k < 32; k++) {
        const float as = al[k] * sv[k], bb = be[k] * bv[k];
        m0 += bv[k] * bv[k]; m1 += as * as; m2 += as * bb; m3 += bb * bb;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m0 += __shfl_xor_sync(0xffffffffu, m0, o); m1 += __shfl_xor_sync(0xffffffffu, m1, o);
        m2 += __shfl_xor_sync(0xffffffffu, m2, o); m3 += __shfl_xor_sync(0xffffffffu, m3, o);
    }
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { red[warp * 4] = m0; red[warp * 4 + 1] = m1; red[warp * 4 + 2] = m2; red[warp * 4 + 3] = m3; }
    utb_bar(3, 256);
    float M[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int w = 0; w < 8; w++) { M[0] += red[w * 4]; M[1] += red[w * 4 + 1]; M[2] += red[w * 4 + 2]; M[3] += red[w * 4 + 3]; }
    const float rb = rsqrtf(M[0] * (1.f / 8192.f) + a.eps_b);
    const float rs = rsqrtf((M[1] + 2.f * rb * M[2] + rb * rb * M[3]) * (1.f / 8192.f) + a.eps_s);
    float* so = a.s_out + (size_t)t * 8192 + e;
    __nv_bfloat16* ho = a.h_out + (size_t)t * 8192 + e;
    #pragma unroll
    for (int q = 0; q < 8; q++) {
        float o4[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) o4[k] = al[4 * q + k] * sv[4 * q + k] + be[4 * q + k] * bv[4 * q + k] * rb;
        *(float4*)(so + 4 * q) = *(float4*)o4;
        const float4 gn = __ldg((const float4*)(a.gnext + e + 4 * q));
        __nv_bfloat162 h2[2];
        h2[0] = __floats2bfloat162_rn(o4[0] * rs * gn.x, o4[1] * rs * gn.y);
        h2[1] = __floats2bfloat162_rn(o4[2] * rs * gn.z, o4[3] * rs * gn.w);
        *(uint2*)(ho + 4 * q) = *(uint2*)h2;
    }
}
// called once by every warp except the producer (warps 0-7 after their units, warp 9 after its drains): 288 threads
template <bool ZM>
DEV void utb_tail(int T, float* out0, int nb, const int* zids, const int* zls, float* zss, float* zr, const UtbArgs& a,
                  int tid, int warp, int lane, int* s_old, float* s_red) {
    utb_bar(2, 288);
    if (tid == 0) { __threadfence(); *s_old = atomicAdd(a.cnt, 1); }
    utb_bar(2, 288);
    const int G = (int)gridDim.x, old = *s_old;
    if constexpr (ZM) {   // one token: its 8 route rows Y[s][nb] (local routes only), ss[s], wts[s]
        if (old != G - 1) return;
        __threadfence();
        if (warp >= 8) return;
        const int e = tid * 32, ls = *zls;
        float bv[32];
        #pragma unroll
        for (int k = 0; k < 32; k++) bv[k] = 0.f;
        bool loc[8]; float cf[8];
        #pragma unroll
        for (int sl = 0; sl < 8; sl++) {
            const int ex = __ldcg(zids + sl) - ls;
            loc[sl] = ex >= 0 && ex < 32;
            cf[sl] = loc[sl] ? __ldcg(a.wts + sl) * rsqrtf(__ldcg(zss + sl) * (1.f / 4096.f) + 1e-8f) : 0.f;
        }
        if (e < nb) {
            #pragma unroll
            for (int sl = 0; sl < 8; sl++) {
                if (!loc[sl]) continue;
                float* yr = out0 + (size_t)sl * nb + e;
                #pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 y4 = __ldcg((const float4*)(yr + 4 * q));
                    bv[4 * q] += cf[sl] * y4.x; bv[4 * q + 1] += cf[sl] * y4.y; bv[4 * q + 2] += cf[sl] * y4.z; bv[4 * q + 3] += cf[sl] * y4.w;
                    *(float4*)(yr + 4 * q) = make_float4(0.f, 0.f, 0.f, 0.f);   // Y row zero for the next call
                }
            }
        }
        if (e < 4096) {   // moe8's accumulator rows of the local routes, zero for the next call
            #pragma unroll
            for (int sl = 0; sl < 8; sl++) {
                if (!loc[sl]) continue;
                float4* zp4 = (float4*)(zr + (size_t)sl * 4096 + e);
                #pragma unroll
                for (int q = 0; q < 8; q++) zp4[q] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        if (tid < 8) zss[tid] = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            const float4 g = __ldg((const float4*)(a.gb + e + 4 * q));
            bv[4 * q] *= g.x; bv[4 * q + 1] *= g.y; bv[4 * q + 2] *= g.z; bv[4 * q + 3] *= g.w;
        }
        utb_token(a, bv, 0, e, s_red, tid);
        for (int i = tid; i < a.zn4; i += 256) a.zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    } else {
        if (tid == 0) {
            int v;
            do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a.cnt) : "memory"); } while (v < G);
        }
        utb_bar(2, 288);
        const int t = (int)blockIdx.x;
        if (t >= T || warp >= 8) return;
        const int e = tid * 32;
        float bv[32];
        if (e < nb) {
            float* br = out0 + (size_t)t * nb + e;
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                *(float4*)&bv[4 * q] = __ldcg((const float4*)(br + 4 * q));
                *(float4*)(br + 4 * q) = make_float4(0.f, 0.f, 0.f, 0.f);   // persistent split-K accumulator, zero for the next call
            }
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                const float4 g = __ldg((const float4*)(a.gb + e + 4 * q));
                bv[4 * q] *= g.x; bv[4 * q + 1] *= g.y; bv[4 * q + 2] *= g.z; bv[4 * q + 3] *= g.w;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 32; k++) bv[k] = 0.f;
        }
        utb_token(a, bv, t, e, s_red, tid);
        for (int i = t * 256 + tid; i < a.zn4; i += T * 256) a.zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

'''
anchor = "wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,\n             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,\n             const unsigned char* __restrict__ wm_base"
assert s.count(anchor) == 1
i = s.index(anchor)
j = s.rfind("template <", 0, i)
assert j > 0 and i - j < 200, (i - j)
s = s[:j] + TAIL + s[j:]
rep('''             const float* __restrict__ zgs2, const float* __restrict__ zpw, float* __restrict__ zss) {
    // zr != nullptr: z-mode (build_v179.py): B column c = bf16(z[c] * gs2 * pw) of route c = t * 8 + s, T = 8 * tokens
    extern __shared__ __align__(1024) unsigned char smem_raw[];''', '''             const float* __restrict__ zgs2, const float* __restrict__ zpw, float* __restrict__ zss, const UtbArgs ua) {
    // zr != nullptr: z-mode (build_v179.py): B column c = bf16(z[c] * gs2 * pw) of route c = t * 8 + s, T = 8 * tokens
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    __shared__ int utb_old;
    __shared__ float utb_red[32];''')
# side warp end
rep('''        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);
        return;
    }''', '''        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);
        if (ua.on) utb_tail<zm>(T, out0, N0, zids, zls, zss, const_cast<float*>(zr), ua, tid, warp, lane, &utb_old, utb_red);
        return;
    }''')
# consumer end
rep('''        flush(rb);
    }
}
static void make_map_rows(''', '''        flush(rb);
    }
    if (ua.on) utb_tail<zm>(T, out0, N0, zids, zls, zss, const_cast<float*>(zr), ua, tid, warp, lane, &utb_old, utb_red);
}
static void make_map_rows(''')
# launcher: trailing defaulted argument
rep('''                         const int* zls = nullptr, const float* zgs2 = nullptr, const float* zpw = nullptr, float* zss = nullptr) {
    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;''', '''                         const int* zls = nullptr, const float* zgs2 = nullptr, const float* zpw = nullptr, float* zss = nullptr,
                         const UtbArgs& ua = UTB_NONE) {
    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;''')
rep('''    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
               wm_base, wm_U, wm_G, wm_skip, wm_n, zr, zids, zls, zgs2, zpw, zss);
}''', '''    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
               wm_base, wm_U, wm_G, wm_skip, wm_n, zr, zids, zls, zgs2, zpw, zss, ua);
}''')
# host entries with the boundary arguments
HOST = r'''
static UtbArgs utb_args(torch::Tensor cnt, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor gb,
                        torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb, torch::Tensor wts, double eps_b, double eps_s) {
    UtbArgs a;
    a.cnt = cnt.data_ptr<int>(); a.s = s.data_ptr<float>(); a.alpha = alpha.data_ptr<float>(); a.beta = beta.data_ptr<float>();
    a.gnext = gnext.data_ptr<float>(); a.gb = gb.data_ptr<float>(); a.s_out = s_out.data_ptr<float>(); a.h_out = (__nv_bfloat16*)h_out.data_ptr();
    a.zp = (float4*)zb.data_ptr<float>(); a.zn4 = (int)(zb.numel() / 4); a.eps_b = (float)eps_b; a.eps_s = (float)eps_s;
    a.wts = wts.numel() ? wts.data_ptr<float>() : nullptr; a.on = 1;
    return a;
}
// z-mode unpooler + the final boundary of token 0 by the last CTA (bnd4z's math)
void wgemmz_b(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
              torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew, torch::Tensor cnt, torch::Tensor s, torch::Tensor alpha,
              torch::Tensor beta, torch::Tensor gnext, torch::Tensor gb, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb,
              torch::Tensor wts) {
    const int T = (int)ids.size(0) * 8, K = 4096;
    TORCH_CHECK(T == 8 && Y.size(0) >= T && Y.size(1) == N && ss.numel() >= T && s.size(0) == 1, "wgemmz_b: one token (8 route columns)");
    TORCH_CHECK((long)(N / 128) * (K / 64) <= 132L * 4, "wgemmz_b: at most 4 units per CTA");
    CUtensorMap xm;
    make_map_rows(&xm, z.data_ptr(), 64, 8192, 8);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* yo = Y.data_ptr<float>();
    const float* zr = z.data_ptr<float>(); const int* zi = ids.data_ptr<int>(); const int* zl = ls.data_ptr<int>();
    const float* zg = gs2.data_ptr<float>(); const float* zw = pw.data_ptr<float>(); float* zs = ss.data_ptr<float>();
    const int pr = (int)(prew & 0xff);
    const UtbArgs ua = utb_args(cnt, s, alpha, beta, gnext, gb, s_out, h_out, zb, wts, 1e-8, 1e-5);
    wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, nullptr, 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs, ua);
}
// fp32 unpooler (2 <= T <= 8) + the final boundary of every token after the end-of-kernel count (bnd4's math, disc 2)
void wgemm_b(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, int64_t N, int64_t prew, torch::Tensor cnt, torch::Tensor s,
             torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor gb, torch::Tensor s_out, torch::Tensor h_out,
             torch::Tensor zb) {
    int T = x.size(0), K = x.size(1);
    TORCH_CHECK(T <= 8 && out0.size(1) == N && out0.scalar_type() == at::kFloat && s.size(0) == T, "wgemm_b: fp32 f, T <= 8");
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, 8);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o0 = out0.data_ptr<float>();
    const UtbArgs ua = utb_args(cnt, s, alpha, beta, gnext, gb, s_out, h_out, zb, zb.slice(0, 0, 0), 1e-8, 1e-5);
    wgemm_launch<8, 6>(xm, wp, o0, o0, T, (int)N, K, (int)N, 1, nullptr, 0, (int)(prew & 0xffff), 132, nullptr, 0, 0, 0, 0,
                       nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ua);
}
'''
anchor2 = "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,\n           int64_t prew) {"
assert s.count(anchor2) == 1
s = s.replace(anchor2, HOST + anchor2)
# cpp declarations + function list
decl = "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);"
assert s.count(decl) == 1
s = s.replace(decl, decl + "\nvoid wgemmz_b(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw, torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew, torch::Tensor cnt, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor gb, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb, torch::Tensor wts);\nvoid wgemm_b(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, int64_t N, int64_t prew, torch::Tensor cnt, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor gb, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb);")
rep('"wgemmz", "bnd4z"],', '"wgemmz", "bnd4z", "wgemmz_b", "wgemm_b"],')

# ---- Python
rep('''_PTP = int(os.environ.get("MUSE_PTP", "1"))   # v277: T <= 32 pooler-tail prep (moeprep's work inside wgemmc; no moeprep kernel)''',
    '''_PTP = int(os.environ.get("MUSE_PTP", "1"))   # v277: T <= 32 pooler-tail prep (moeprep's work inside wgemmc; no moeprep kernel)
_UTB = int(os.environ.get("MUSE_UTB", "1"))   # v278: T <= 8 unpooler-tail boundary (bnd4 #2 / bnd4z inside wgemm / wgemmz)''')
rep('''        ws0 = st["ws0"][:nz + 8]   # v271: + [router counter, routed tokens]; v277: + [done counter] (zero at rest, last boundary)''',
    '''        ws0 = st["ws0"][:nz + 12]   # v271: + [router counter, routed tokens]; v277 / v278: + [done counters] (zero at rest, last boundary)''')
rep('''        assert nz + 8 <= st["ws0"].numel()
        ws0 = st["ws0"][:nz + 8]   # v277: + [done counter] for the pooler-tail prep''', '''        assert nz + 12 <= st["ws0"].numel()
        ws0 = st["ws0"][:nz + 12]   # v277 / v278: + [done counters] for the pooler-tail prep and the unpooler-tail boundary''')
rep('''    if T <= 8 and ucz:
        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW)
    elif T <= 8:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)''',
    '''    utb = False
    if _UTB and T <= 8 and (ucz or plz is None):   # v278: the unpooler finishes the final boundary in its tail
        s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
        hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        ucnt = ws0[nz + 8:nz + 12].view(torch.int32)
        if ucz:
            ext.wgemmz_b(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW,
                         ucnt, s1, st["a2"], st["b2"], st["g_next"], st["g_postffn"], s2, hid, ws0, wts)
        else:
            ext.wgemm_b(st["unpooler_t"], moe, f, nf, _PREW, ucnt, s1, st["a2"], st["b2"], st["g_next"], st["g_postffn"], s2, hid, ws0)
        utb = True
    elif T <= 8 and ucz:
        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW)
    elif T <= 8:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)''')
rep('''    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= 2 and not _BND4_SMALL:''', '''    if not utb:
        s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
        hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if utb:
        pass
    elif T <= 2 and not _BND4_SMALL:''')
s = s.replace('"muse_layer_v277"', '"muse_layer_v278"').replace('"muse_layer_v277_attn"', '"muse_layer_v278_attn"')
s = s.replace('"muse_layer_v277_px"', '"muse_layer_v278_px"').replace('"muse_layer_v277_m8"', '"muse_layer_v278_m8"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
