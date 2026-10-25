"""sub_v57 = sub_v56 with multi-token boundary kernels for T > 128: one CTA (1024 threads) handles TPC = 2..4 tokens,
the per-feature constants are loaded once per CTA (not per token) and the two RMS reductions of all its tokens share
the block barriers."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v56.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v57.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


KER = r'''
// N sums at once over the block (every warp ends with all N totals); sh: [N][32]
template <int N> DEV void block_sum_n(float (&v)[N], float* sh) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int j = 0; j < N; j++) v[j] = warp_sum(v[j]);
    __syncthreads();
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < N; j++) sh[j * 32 + warp] = v[j];
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < N; j++) v[j] = warp_sum(lane < (int)(blockDim.x >> 5) ? sh[j * 32 + lane] : 0.f);
}
// boundary1 / boundary2 with TPC tokens per CTA (T > 128): constants once per CTA, shared reductions
template <int TPC>
__global__ void __launch_bounds__(1024) boundary1m_kernel(const float* __restrict__ a, const float* __restrict__ s,
        const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gain,
        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T) {
    __shared__ float sh[TPC * 32];
    const int t0 = blockIdx.x * TPC, i0 = threadIdx.x * 8;
    float al[8], be[8], gn[8], sv[TPC][8], av[TPC][8];
    *(float4*)&al[0] = __ldg((const float4*)(alpha + i0)); *(float4*)&al[4] = __ldg((const float4*)(alpha + i0 + 4));
    *(float4*)&be[0] = __ldg((const float4*)(beta + i0)); *(float4*)&be[4] = __ldg((const float4*)(beta + i0 + 4));
    *(float4*)&gn[0] = __ldg((const float4*)(gain + i0)); *(float4*)&gn[4] = __ldg((const float4*)(gain + i0 + 4));
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        const int t = min(t0 + j, T - 1);
        const float* sr = s + (size_t)t * 8192 + i0;
        *(float4*)&sv[j][0] = __ldg((const float4*)sr); *(float4*)&sv[j][4] = __ldg((const float4*)(sr + 4));
    }
    PDL_WAIT(); PDL_TRIGGER();
    float ss[TPC];
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        const int t = min(t0 + j, T - 1);
        const float* ar = a + (size_t)t * 8192 + i0;
        *(float4*)&av[j][0] = __ldcg((const float4*)ar); *(float4*)&av[j][4] = __ldcg((const float4*)(ar + 4));
        ss[j] = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) ss[j] += av[j][k] * av[j][k];
    }
    block_sum_n<TPC>(ss, sh);
    float ss2[TPC];
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        const float ra = rsqrtf(ss[j] * (1.f / 8192.f) + 1e-8f);
        ss2[j] = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            sv[j][k] = al[k] * sv[j][k] + be[k] * (av[j][k] * ra);
            ss2[j] += sv[j][k] * sv[j][k];
        }
    }
    block_sum_n<TPC>(ss2, sh);
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        const int t = t0 + j;
        if (t >= T) break;
        const float rs = rsqrtf(ss2[j] * (1.f / 8192.f) + 1e-5f);
        float* so = s_out + (size_t)t * 8192 + i0;
        *(float4*)so = *(float4*)&sv[j][0]; *(float4*)(so + 4) = *(float4*)&sv[j][4];
        __align__(16) __nv_bfloat162 hv[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(sv[j][2 * k] * rs * gn[2 * k], sv[j][2 * k + 1] * rs * gn[2 * k + 1]);
        *(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
    }
}
template <int TPC>
__global__ void __launch_bounds__(1024) boundary2m_kernel(const float* __restrict__ f, int nf, const float* __restrict__ s,
        const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gain_f,
        const float* __restrict__ gain_n, float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float4* __restrict__ zp,
        int zn4, int T) {
    __shared__ float sh[TPC * 32];
    const int t0 = blockIdx.x * TPC, i0 = threadIdx.x * 8;
    float al[8], be[8], gf[8], gn[8], sv[TPC][8], fv[TPC][8];
    *(float4*)&al[0] = __ldg((const float4*)(alpha + i0)); *(float4*)&al[4] = __ldg((const float4*)(alpha + i0 + 4));
    *(float4*)&be[0] = __ldg((const float4*)(beta + i0)); *(float4*)&be[4] = __ldg((const float4*)(beta + i0 + 4));
    *(float4*)&gf[0] = __ldg((const float4*)(gain_f + i0)); *(float4*)&gf[4] = __ldg((const float4*)(gain_f + i0 + 4));
    *(float4*)&gn[0] = __ldg((const float4*)(gain_n + i0)); *(float4*)&gn[4] = __ldg((const float4*)(gain_n + i0 + 4));
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        const int t = min(t0 + j, T - 1);
        const float* sr = s + (size_t)t * 8192 + i0;
        *(float4*)&sv[j][0] = __ldcg((const float4*)sr); *(float4*)&sv[j][4] = __ldcg((const float4*)(sr + 4));
    }
    PDL_WAIT(); PDL_TRIGGER();
    float ss[TPC];
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        const int t = min(t0 + j, T - 1);
        if (i0 < nf) {
            const float* fr = f + (size_t)t * nf + i0;
            *(float4*)&fv[j][0] = __ldcg((const float4*)fr); *(float4*)&fv[j][4] = __ldcg((const float4*)(fr + 4));
            #pragma unroll
            for (int k = 0; k < 8; k++) fv[j][k] *= gf[k];
        } else {
            #pragma unroll
            for (int k = 0; k < 8; k++) fv[j][k] = 0.f;
        }
        ss[j] = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) ss[j] += fv[j][k] * fv[j][k];
    }
    block_sum_n<TPC>(ss, sh);
    float ss2[TPC];
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        const float rf = rsqrtf(ss[j] * (1.f / 8192.f) + 1e-8f);
        ss2[j] = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            sv[j][k] = al[k] * sv[j][k] + be[k] * (fv[j][k] * rf);
            ss2[j] += sv[j][k] * sv[j][k];
        }
    }
    block_sum_n<TPC>(ss2, sh);
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        const int t = t0 + j;
        if (t >= T) break;
        const float rs = rsqrtf(ss2[j] * (1.f / 8192.f) + 1e-5f);
        float* so = s_out + (size_t)t * 8192 + i0;
        *(float4*)so = *(float4*)&sv[j][0]; *(float4*)(so + 4) = *(float4*)&sv[j][4];
        __align__(16) __nv_bfloat162 hv[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(sv[j][2 * k] * rs * gn[2 * k], sv[j][2 * k + 1] * rs * gn[2 * k + 1]);
        *(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zn4; i += gridDim.x * blockDim.x) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
'''
anchor = "// FFN boundary: f' = f*(1+w_pf) (zeros past nf); stream2 = a2*s1 + b2*rms(f', 1e-8);"
assert s.count(anchor) == 1
s = s.replace(anchor, KER + anchor)
rep("""    int T = a.size(0);
    launch_pdl(boundary1_kernel, dim3(T), dim3(1024), 0, at::cuda::getCurrentCUDAStream(), 
        a.data_ptr<float>(), s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(), gain.data_ptr<float>(),
        s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr());""", """    int T = a.size(0);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    const float *ap = a.data_ptr<float>(), *sp = s.data_ptr<float>(), *alp = alpha.data_ptr<float>(), *bep = beta.data_ptr<float>(),
                *gp = gain.data_ptr<float>();
    float* so = s_out.data_ptr<float>();
    __nv_bfloat16* ho = (__nv_bfloat16*)h_out.data_ptr();
    if (T > 256) launch_pdl(boundary1m_kernel<4>, dim3((T + 3) / 4), dim3(1024), 0, st, ap, sp, alp, bep, gp, so, ho, T);
    else if (T > 128) launch_pdl(boundary1m_kernel<2>, dim3((T + 1) / 2), dim3(1024), 0, st, ap, sp, alp, bep, gp, so, ho, T);
    else launch_pdl(boundary1_kernel, dim3(T), dim3(1024), 0, st, ap, sp, alp, bep, gp, so, ho);""")
old_b2 = s[s.index("void boundary2(torch::Tensor f"):]
old_b2 = old_b2[:old_b2.index("\n}\n") + 3]
new_b2 = """void boundary2(torch::Tensor f, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain_f,
               torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb) {
    int T = s.size(0);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    const float *fp = f.data_ptr<float>(), *sp = s.data_ptr<float>(), *alp = alpha.data_ptr<float>(), *bep = beta.data_ptr<float>(),
                *gfp = gain_f.data_ptr<float>(), *gnp = gain_n.data_ptr<float>();
    float* so = s_out.data_ptr<float>();
    __nv_bfloat16* ho = (__nv_bfloat16*)h_out.data_ptr();
    float4* zp = (float4*)zb.data_ptr();
    const int nf = (int)f.size(1), zn4 = (int)(zb.numel() / 4);
    if (T > 256) launch_pdl(boundary2m_kernel<4>, dim3((T + 3) / 4), dim3(1024), 0, st, fp, nf, sp, alp, bep, gfp, gnp, so, ho, zp, zn4, T);
    else if (T > 128) launch_pdl(boundary2m_kernel<2>, dim3((T + 1) / 2), dim3(1024), 0, st, fp, nf, sp, alp, bep, gfp, gnp, so, ho, zp, zn4, T);
    else launch_pdl(boundary2_kernel, dim3(T), dim3(1024), 0, st, fp, nf, sp, alp, bep, gfp, gnp, so, ho, zp, zn4);
}
"""
print(old_b2[:300])
s = s.replace(old_b2, new_b2)
for a, b in (('"muse_layer_v56"', '"muse_layer_v57"'), ('"muse_layer_v56_attn"', '"muse_layer_v57_attn"'),
             ('"muse_layer_v56_moe"', '"muse_layer_v57_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
