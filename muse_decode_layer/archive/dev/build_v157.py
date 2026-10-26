"""v157 = v156 + moe8's combine folded into the unpooler GEMV (wgemm, T <= _MOE8_MAXT): after its PDL wait every wgemm CTA
computes x = sum over each token's local routes of topw x rsqrt(mean ((1 + w) z)^2 + 1e-8) x (1 + w) z from moe8's fp32
route rows (2-3 routes at d1: ~48 KB of L2 reads per CTA), stores x (bf16, identical in every CTA) into the x buffer its
TMA reads, fences the async proxy and only then issues the x tiles. moe8's z rows now live in ws0 right after the
attention counters, so the final bnd4 (after the unpooler, PDL) re-zeroes them with the counters. Removes the separate
combine kernel and one PDL hand-off (~3.3 us -> ~1 us on the d1 critical path, H100).
python build_v157.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v156.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v157.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v157"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


# ---- wgemm kernel: CIU parameters
rep("""             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const unsigned char* __restrict__ wm_base, int wm_U, int wm_G, int wm_skip, int wm_n) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];""",
    """             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const unsigned char* __restrict__ wm_base, int wm_U, int wm_G, int wm_skip, int wm_n,
             const float* __restrict__ cz, const int* __restrict__ cids, const int* __restrict__ cls,
             const float* __restrict__ ctopw, const float* __restrict__ cpw, __nv_bfloat16* __restrict__ cx) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    __shared__ int ciu_lr[64];          // CIU (combine in unpooler): moe8's local routes, their sums of squares, weights
    __shared__ float ciu_ssw[8][64];
    __shared__ float ciu_coef[64];
    __shared__ int ciu_n;""")
# producer: the x tiles wait for the consumers' x (CIU)
rep("""            PDL_WAIT();
            PDL_TRIGGER();
            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            for (int i = 0; i < npre; i++) {""",
    """            PDL_WAIT();
            PDL_TRIGGER();
            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
        }
        if (cz) asm volatile("bar.sync 3, 288;" ::: "memory");   // CIU: the consumers stored x
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            for (int i = 0; i < npre; i++) {""")
# consumers: build x before their loop (CIU) -- inside wgemm_kernel only (wgemmc has the same lines)
_k0 = s.index("wgemm_kernel(const __grid_constant__ CUtensorMap xmap")
_k1 = s.index("static void make_map_rows(", _k0)
_body = s[_k0:_k1]
_old_c = """    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];"""
assert _body.count(_old_c) == 1, _body.count(_old_c)
_body = _body.replace(_old_c, """    PDL_WAIT();
    if (cz) {   // CIU: x[t] = sum_r coef_r (1 + w) z_r over token t's local routes; thread tid owns features [16 tid, +16)
        if (warp == 0) {
            const int ls = *cls, npairs = T * 8;
            const int e0 = lane < npairs ? __ldg(cids + lane) - ls : -1;
            const int e1 = lane + 32 < npairs ? __ldg(cids + lane + 32) - ls : -1;
            const bool l0 = e0 >= 0 && e0 < 32, l1 = e1 >= 0 && e1 < 32;
            const unsigned b0 = __ballot_sync(0xffffffffu, l0), b1 = __ballot_sync(0xffffffffu, l1);
            if (l0) ciu_lr[__popc(b0 & ((1u << lane) - 1))] = lane;
            if (l1) ciu_lr[__popc(b0) + __popc(b1 & ((1u << lane) - 1))] = lane + 32;
            if (lane == 0) ciu_n = __popc(b0) + __popc(b1);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        const int nlr = ciu_n, f0 = tid * 16;
        float pw[16];
        #pragma unroll
        for (int q4 = 0; q4 < 4; q4++) {
            const float4 w = __ldg(reinterpret_cast<const float4*>(cpw + f0) + q4);
            pw[4 * q4] = w.x; pw[4 * q4 + 1] = w.y; pw[4 * q4 + 2] = w.z; pw[4 * q4 + 3] = w.w;
        }
        for (int r0 = 0; r0 < nlr; r0 += 4) {   // sums of squares, 4 routes' loads in flight
            float4 v[4][4];
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) {
                const int r = min(r0 + rr, nlr - 1);
                const float4* zr = reinterpret_cast<const float4*>(cz + (size_t)ciu_lr[r] * 4096 + f0);
                #pragma unroll
                for (int q4 = 0; q4 < 4; q4++) v[rr][q4] = __ldcg(zr + q4);
            }
            #pragma unroll
            for (int rr = 0; rr < 4; rr++) {
                float ss = 0.f;
                #pragma unroll
                for (int q4 = 0; q4 < 4; q4++) {
                    const float a = v[rr][q4].x * pw[4 * q4], b = v[rr][q4].y * pw[4 * q4 + 1];
                    const float c = v[rr][q4].z * pw[4 * q4 + 2], e = v[rr][q4].w * pw[4 * q4 + 3];
                    ss += a * a + b * b + c * c + e * e;
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                if (lane == 0 && r0 + rr < nlr) ciu_ssw[warp][r0 + rr] = ss;
            }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (tid < nlr) {
            float ss = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; w++) ss += ciu_ssw[w][tid];
            ciu_coef[tid] = __ldg(ctopw + ciu_lr[tid]) * rsqrtf(ss * (1.f / 4096.f) + 1e-8f);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        // only the k-chunks this CTA's units read (64 features each; ~8 CTAs share a chunk): the same 8 KB stored by
        // every CTA serialized in L2 (+15 us)
        const int nch = nu < KC ? nu : KC;
        for (int ci = tid >> 6; ci < nch; ci += 4) {
            const int f = ((u0 + ci) % KC) * 64 + (tid & 63);
            const float pwf = __ldg(cpw + f);
            for (int t = 0; t < T; t++) {
                float o = 0.f;
                for (int r = 0; r < nlr; r++) {
                    const int rt = ciu_lr[r];
                    if ((rt >> 3) == t) o += ciu_coef[r] * pwf * __ldcg(cz + (size_t)rt * 4096 + f);
                }
                cx[(size_t)t * 4096 + f] = __float2bfloat16_rn(o);
            }
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");   // our stores, before our producer's TMA reads x
        asm volatile("bar.sync 3, 288;" ::: "memory");
    }
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];""")
s = s[:_k0] + _body + s[_k1:]
# launcher: pass the CIU pointers (default off)
rep("""                         float4* zp, int zn4, int prew, int grid = 132, const unsigned char* wm_base = nullptr, int wm_U = 0,
                         int wm_G = 0, int wm_skip = 0, int wm_n = 0) {""",
    """                         float4* zp, int zn4, int prew, int grid = 132, const unsigned char* wm_base = nullptr, int wm_U = 0,
                         int wm_G = 0, int wm_skip = 0, int wm_n = 0, const float* cz = nullptr, const int* cids = nullptr,
                         const int* cls = nullptr, const float* ctopw = nullptr, const float* cpw = nullptr,
                         __nv_bfloat16* cx = nullptr) {""")
rep("""    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
               wm_base, wm_U, wm_G, wm_skip, wm_n);""",
    """    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
               wm_base, wm_U, wm_G, wm_skip, wm_n, cz, cids, cls, ctopw, cpw, cx);""")
# host entry: wgemm_ciu (T <= 8 slice, 6 stages, all SMs)
rep("""void wgemmw(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_skip, int64_t wm_n) {""",
    """void wgemm_ciu(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1,
               torch::Tensor zbuf, int64_t prew, torch::Tensor cz, torch::Tensor cids, torch::Tensor cls, torch::Tensor ctopw,
               torch::Tensor cpw) {
    float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
    int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
    int T = x.size(0), K = x.size(1);
    TORCH_CHECK(T <= 8 && K == 4096, "wgemm_ciu: T <= 8, K 4096");
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, 8);
    wgemm_launch<8, 6>(xm, (const unsigned char*)wpk.data_ptr(), out0.data_ptr<float>(), out1.data_ptr<float>(), T, (int)N, K,
                       (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, 0, 0, 0, 0, cz.data_ptr<float>(), cids.data_ptr<int>(),
                       cls.data_ptr<int>(), ctopw.data_ptr<float>(), cpw.data_ptr<float>(), (__nv_bfloat16*)x.data_ptr());
}

void wgemmw(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_skip, int64_t wm_n) {""")
# CPP declaration + exported function list
rep("""void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);""",
    """void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);
void wgemm_ciu(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1,
               torch::Tensor zbuf, int64_t prew, torch::Tensor cz, torch::Tensor cids, torch::Tensor cls, torch::Tensor ctopw,
               torch::Tensor cpw);""")
m = re.search(r'functions=\[([^\]]*"wgemm"[^\]]*)\]', s)
assert m, "function list"
s = s[:m.start(1)] + m.group(1) + ', "wgemm_ciu"' + s[m.end(1):]
# ---- python: z inside ws0 (after the counters), no combine kernel, the unpooler builds x, the final bnd4 re-zeroes z
rep('    st["ws0"] = torch.zeros(GEMV_MAX_T * QKV_N + 65536, device=dev, dtype=torch.float32)',
    '    st["ws0"] = torch.zeros(max(GEMV_MAX_T * QKV_N + 65536, _M8Z0 + 64 * 4096), device=dev, dtype=torch.float32)')
rep("\n_MOE8_MAXT = 1\n", "\n_MOE8_MAXT = 1\n_M8Z0 = 4096   # moe8's z rows live in ws0 from here (after the attention counters): the final bnd4 re-zeroes them\n")
rep('''            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"])
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe)''',
    '''            m8z = st["ws0"][_M8Z0:_M8Z0 + 64 * 4096].view(64, 4096)
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], m8z, st["mgrid"])''')
rep('''    if T <= 8:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)''',
    '''    if T <= 8 and _MOE8 and T <= _MOE8_MAXT:   # moe8's combine inside the unpooler (x from the route rows)
        ext.wgemm_ciu(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW,
                      st["ws0"][_M8Z0:_M8Z0 + 64 * 4096], ids, data["local_start"], wts, st["post_w32"])
        ws0 = st["ws0"][:_M8Z0 + T * 8 * 4096]   # the final bnd4 re-zeroes the counters and moe8's z rows
    elif T <= 8:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)''')
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
