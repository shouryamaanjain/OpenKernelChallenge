"""v112 = v109 + bnd4: residual boundaries for T >= 3 as clusters of 4 CTAs (2048 features each) per group of TPC
tokens, one moment pass + one DSMEM all-reduce (replaces boundary1_kernel / boundary2_kernel: one 1024-thread CTA per
token, two block reductions, every CTA re-reading 96-128 KB of per-feature constants)."""
import re

D = "/home/ubuntu/okc-work/muse_decode_layer/"
src = open(D + "sub_v109.py").read()


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:100])
    return s.replace(old, new)


KERN = r'''
// ---------------------------------------------------------------------------------------------
// Residual boundary for T >= 3: s_out = alpha*s + beta*rms(b*gb, eps_b) ; h_out = bf16(rms(s_out, eps_s) * gnext).
// Clusters of 4 CTAs per group of TPC tokens: CTA rank r takes features [2048 r, 2048 r + 2048) (256 threads x 8).
// One pass computes the per-token moments |b'|^2, |alpha s|^2, <alpha s, beta b'>, |beta b'|^2 (b' = b*gb) over the
// CTA's features; the four CTAs all-reduce them through distributed shared memory (one cluster barrier), so every CTA
// knows both RMS factors (|s_out|^2 = m1 + 2 rb m2 + rb^2 m3) and writes its slice of s_out and h_out.
// b has nb columns (zero beyond); the constants and s load before the PDL wait (only b comes from the previous kernel).
// ---------------------------------------------------------------------------------------------
DEV uint32_t cl_mapa(uint32_t saddr, int rank) {
    uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(saddr), "r"(rank)); return r;
}
DEV void cl_st(uint32_t addr, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory"); }
DEV int cl_rank() { int r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cl_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV void ld8(float* d, const float* p) { *(float4*)&d[0] = __ldg((const float4*)p); *(float4*)&d[4] = __ldg((const float4*)(p + 4)); }
DEV void ld8cg(float* d, const float* p) { *(float4*)&d[0] = __ldcg((const float4*)p); *(float4*)&d[4] = __ldcg((const float4*)(p + 4)); }

template <int TPC>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256) bnd4_kernel(
        const float* __restrict__ b, int nb, const float* __restrict__ gb, const float* __restrict__ s,
        const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gnext,
        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
        float4* __restrict__ zp, int zn4, int disc) {
    __shared__ float red[4][TPC * 4];     // [source rank][token * 4 + moment]
    __shared__ float wred[8][TPC * 4];    // per-warp partials
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rank = cl_rank();
    cl_arrive_relaxed();                  // this CTA has started: the others may push into its smem after their wait
    const int t0 = blockIdx.y * TPC;
    const int e = rank * 2048 + tid * 8;
    float al[8], be[8], gn[8], gv[8], sv[TPC][8], bv[TPC][8];
    ld8(al, alpha + e); ld8(be, beta + e); ld8(gn, gnext + e);
    if (gb) ld8(gv, gb + e);
    else {
        #pragma unroll
        for (int k = 0; k < 8; k++) gv[k] = 1.f;
    }
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j < T) ld8cg(sv[j], s + (size_t)(t0 + j) * 8192 + e);
        else {
            #pragma unroll
            for (int k = 0; k < 8; k++) sv[j][k] = 0.f;
        }
    }
    PDL_WAIT(); PDL_TRIGGER();
    const bool hb = e < nb;
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j < T && hb) {
            ld8cg(bv[j], b + (size_t)(t0 + j) * nb + e);
            #pragma unroll
            for (int k = 0; k < 8; k++) bv[j][k] *= gv[k];
        } else {
            #pragma unroll
            for (int k = 0; k < 8; k++) bv[j][k] = 0.f;
        }
    }
    float m[TPC * 4];
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const float as = al[k] * sv[j][k], bb = be[k] * bv[j][k];
            m0 += bv[j][k] * bv[j][k]; m1 += as * as; m2 += as * bb; m3 += bb * bb;
        }
        m[4 * j] = m0; m[4 * j + 1] = m1; m[4 * j + 2] = m2; m[4 * j + 3] = m3;
    }
    #pragma unroll
    for (int i = 0; i < TPC * 4; i++) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m[i] += __shfl_xor_sync(0xffffffffu, m[i], o);
    }
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < TPC * 4; i++) wred[warp][i] = m[i];
    }
    __syncthreads();
    // every thread's b values are in registers: the previous kernel's output rows are dead (no write-back)
    if (disc && hb && (tid & 3) == 0) {
        #pragma unroll
        for (int j = 0; j < TPC; j++)
            if (t0 + j < T) asm volatile("discard.global.L2 [%0], 128;" :: "l"(b + (size_t)(t0 + j) * nb + e) : "memory");
    }
    cl_wait();   // every CTA of the cluster has started (pairs with the relaxed arrive above)
    if (tid < TPC * 4) {
        float v = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; w++) v += wred[w][tid];
        const uint32_t loc = smem_u32(&red[rank][tid]);
        #pragma unroll
        for (int r = 0; r < 4; r++) cl_st(cl_mapa(loc, r), v);
    }
    cl_arrive_release();
    cl_wait();
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j >= T) break;
        float M[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) M[k] = (red[0][4 * j + k] + red[1][4 * j + k]) + (red[2][4 * j + k] + red[3][4 * j + k]);
        const float rb = rsqrtf(M[0] * (1.f / 8192.f) + eps_b);
        const float rs = rsqrtf((M[1] + 2.f * rb * M[2] + rb * rb * M[3]) * (1.f / 8192.f) + eps_s);
        float o[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) o[k] = al[k] * sv[j][k] + be[k] * bv[j][k] * rb;
        float* so = s_out + (size_t)(t0 + j) * 8192 + e;
        *(float4*)so = *(float4*)&o[0]; *(float4*)(so + 4) = *(float4*)&o[4];
        __align__(16) __nv_bfloat162 hv[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(o[2 * k] * rs * gn[2 * k], o[2 * k + 1] * rs * gn[2 * k + 1]);
        *(uint4*)(h_out + (size_t)(t0 + j) * 8192 + e) = *(uint4*)hv;
    }
    for (int i = (blockIdx.y * 4 + rank) * 256 + tid; i < zn4; i += gridDim.x * gridDim.y * 256) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc) {
    const int T = s.size(0);
    const int tpc = T >= 128 ? 4 : (T >= 48 ? 2 : 1);
    const dim3 grid(4, (T + tpc - 1) / tpc);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    const float* gbp = use_gb ? gb.data_ptr<float>() : (const float*)nullptr;
    __nv_bfloat16* hp = (__nv_bfloat16*)h_out.data_ptr();
    float4* zp = (float4*)zb.data_ptr();
    const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);
    if (tpc == 4)
        launch_pdl(bnd4_kernel<4>, grid, dim3(256), 0, st, b.data_ptr<float>(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc);
    else if (tpc == 2)
        launch_pdl(bnd4_kernel<2>, grid, dim3(256), 0, st, b.data_ptr<float>(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc);
    else
        launch_pdl(bnd4_kernel<1>, grid, dim3(256), 0, st, b.data_ptr<float>(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc);
}
'''

# kernel + host wrapper after boundary_mc's host function (main CUDA module)
anchor = """        (unsigned int*)(mom.data_ptr<float>() + T * 4), T, (float)eps_b, (float)eps_s, (float4*)zb.data_ptr(), (int)(zb.numel() / 4));
}
"""
src = rep(src, anchor, anchor + KERN)
src = rep(src, """void boundary_mc(torch::Tensor b, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb, torch::Tensor zb);
\"\"\"""", """void boundary_mc(torch::Tensor b, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb, torch::Tensor zb);
void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
\"\"\"""")
src = rep(src, """functions=["wgemmc", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc", "lts_run"],""",
          """functions=["wgemmc", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc", "bnd4", "lts_run"],""")
# bnd4 for 3 <= T <= 32 (latency-bound there: -1..2 us per boundary); T > 32 keeps the one-CTA-per-token kernels
# (bnd4 is 1-3 us slower at T = 128 / 256)
src = rep(src, """    else:
        ext.boundary1(a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h)""",
          """    elif T <= GEMV_MAX_T:
        ext.bnd4(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1)
    else:
        ext.boundary1(a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h)""")
src = rep(src, """    else:
        ext.boundary2(f, s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid, ws0)""",
          """    elif T <= GEMV_MAX_T:
        ext.bnd4(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 0)
    else:
        ext.boundary2(f, s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid, ws0)""")
src = re.sub(r'"muse_layer_v109(_attn|_moe)?"', lambda m: f'"muse_layer_v112{m.group(1) or ""}"', src)
open(D + "sub_v112.py", "w").write(src)
print("wrote sub_v112.py")
