"""v94 = v91 + the T > 132 glue kernels in one wave: boundary1 / boundary2 (1024 threads, 55-56 registers -> one CTA
per SM: 256 CTAs took two waves at T=256) now hold only the stream / input values across the barriers and load the
per-channel constants after the reductions, under __launch_bounds__(1024, 2); moeprep (512 threads, 272 CTAs at
T=256 vs 264 slots) under __launch_bounds__(512, 3)."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
# ---- boundary1
i = src.index("__global__ void boundary1_kernel(const float* __restrict__ a, const float* __restrict__ s,")
j = src.index("\n}\n", i) + 3
src = src[:i] + """__global__ void __launch_bounds__(1024, 2) boundary1_kernel(const float* __restrict__ a, const float* __restrict__ s,
                                 const float* __restrict__ alpha, const float* __restrict__ beta,
                                 const float* __restrict__ gain, float* __restrict__ s_out,
                                 __nv_bfloat16* __restrict__ h_out) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int i0 = threadIdx.x * 8;
    // the input stream first (DRAM); only `a` comes from the previous kernel. The per-channel constants are loaded
    // after the reductions (L1 / L2 hits) so that 2 CTAs of 1024 threads fit per SM (<= 32 registers)
    float sv[8], av[8];
    const float* sr = s + (size_t)t * 8192 + i0;
    *(float4*)&sv[0] = __ldg((const float4*)sr); *(float4*)&sv[4] = __ldg((const float4*)(sr + 4));
    PDL_WAIT(); PDL_TRIGGER();
    const float* ar = a + (size_t)t * 8192 + i0;
    *(float4*)&av[0] = __ldcg((const float4*)ar); *(float4*)&av[4] = __ldcg((const float4*)(ar + 4));
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) ss += av[k] * av[k];
    const float ra = rsqrtf(block_sum(ss, sh) * (1.f / 8192.f) + 1e-8f);
    if ((threadIdx.x & 3) == 0) l2_discard(ar);   // every thread's a values are in registers (block_sum barrier)
    float ss2 = 0.f;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const float4 al = __ldg((const float4*)(alpha + i0 + 4 * h)), be = __ldg((const float4*)(beta + i0 + 4 * h));
        sv[4 * h + 0] = al.x * sv[4 * h + 0] + be.x * (av[4 * h + 0] * ra);
        sv[4 * h + 1] = al.y * sv[4 * h + 1] + be.y * (av[4 * h + 1] * ra);
        sv[4 * h + 2] = al.z * sv[4 * h + 2] + be.z * (av[4 * h + 2] * ra);
        sv[4 * h + 3] = al.w * sv[4 * h + 3] + be.w * (av[4 * h + 3] * ra);
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) ss2 += sv[k] * sv[k];
    const float rs = rsqrtf(block_sum(ss2, sh) * (1.f / 8192.f) + 1e-5f);
    float* so = s_out + (size_t)t * 8192 + i0;
    *(float4*)so = *(float4*)&sv[0]; *(float4*)(so + 4) = *(float4*)&sv[4];
    const float4 g0 = __ldg((const float4*)(gain + i0)), g1 = __ldg((const float4*)(gain + i0 + 4));
    __align__(16) __nv_bfloat162 hv[4];
    hv[0] = __floats2bfloat162_rn(sv[0] * rs * g0.x, sv[1] * rs * g0.y);
    hv[1] = __floats2bfloat162_rn(sv[2] * rs * g0.z, sv[3] * rs * g0.w);
    hv[2] = __floats2bfloat162_rn(sv[4] * rs * g1.x, sv[5] * rs * g1.y);
    hv[3] = __floats2bfloat162_rn(sv[6] * rs * g1.z, sv[7] * rs * g1.w);
    *(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
}
""" + src[j:]
# ---- boundary2
i = src.index("__global__ void boundary2_kernel(const float* __restrict__ f, int nf, const float* __restrict__ s,")
j = src.index("\n}\n", i) + 3
src = src[:i] + """__global__ void __launch_bounds__(1024, 2) boundary2_kernel(const float* __restrict__ f, int nf, const float* __restrict__ s,
                                 const float* __restrict__ alpha, const float* __restrict__ beta,
                                 const float* __restrict__ gain_f, const float* __restrict__ gain_n,
                                 float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float4* __restrict__ zp, int zn4) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int i0 = threadIdx.x * 8;
    // stream1 (written 2+ kernels back) first: only f comes from the previous kernel; per-channel constants after the
    // reductions (L1 / L2 hits) so that 2 CTAs of 1024 threads fit per SM
    float sv[8], fv[8];
    const float* sr = s + (size_t)t * 8192 + i0;
    *(float4*)&sv[0] = __ldcg((const float4*)sr); *(float4*)&sv[4] = __ldcg((const float4*)(sr + 4));
    PDL_WAIT(); PDL_TRIGGER();
    if (i0 < nf) {
        const float* fr = f + (size_t)t * nf + i0;
        *(float4*)&fv[0] = __ldcg((const float4*)fr); *(float4*)&fv[4] = __ldcg((const float4*)(fr + 4));
        const float4 g0 = __ldg((const float4*)(gain_f + i0)), g1 = __ldg((const float4*)(gain_f + i0 + 4));
        fv[0] *= g0.x; fv[1] *= g0.y; fv[2] *= g0.z; fv[3] *= g0.w;
        fv[4] *= g1.x; fv[5] *= g1.y; fv[6] *= g1.z; fv[7] *= g1.w;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; k++) fv[k] = 0.f;
    }
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) ss += fv[k] * fv[k];
    const float rf = rsqrtf(block_sum(ss, sh) * (1.f / 8192.f) + 1e-8f);
    float ss2 = 0.f;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const float4 al = __ldg((const float4*)(alpha + i0 + 4 * h)), be = __ldg((const float4*)(beta + i0 + 4 * h));
        sv[4 * h + 0] = al.x * sv[4 * h + 0] + be.x * (fv[4 * h + 0] * rf);
        sv[4 * h + 1] = al.y * sv[4 * h + 1] + be.y * (fv[4 * h + 1] * rf);
        sv[4 * h + 2] = al.z * sv[4 * h + 2] + be.z * (fv[4 * h + 2] * rf);
        sv[4 * h + 3] = al.w * sv[4 * h + 3] + be.w * (fv[4 * h + 3] * rf);
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) ss2 += sv[k] * sv[k];
    const float rs = rsqrtf(block_sum(ss2, sh) * (1.f / 8192.f) + 1e-5f);
    float* so = s_out + (size_t)t * 8192 + i0;
    *(float4*)so = *(float4*)&sv[0]; *(float4*)(so + 4) = *(float4*)&sv[4];
    const float4 n0 = __ldg((const float4*)(gain_n + i0)), n1 = __ldg((const float4*)(gain_n + i0 + 4));
    __align__(16) __nv_bfloat162 hv[4];
    hv[0] = __floats2bfloat162_rn(sv[0] * rs * n0.x, sv[1] * rs * n0.y);
    hv[1] = __floats2bfloat162_rn(sv[2] * rs * n0.z, sv[3] * rs * n0.w);
    hv[2] = __floats2bfloat162_rn(sv[4] * rs * n1.x, sv[5] * rs * n1.y);
    hv[3] = __floats2bfloat162_rn(sv[6] * rs * n1.z, sv[7] * rs * n1.w);
    *(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zn4; i += gridDim.x * blockDim.x) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
""" + src[j:]
rep("""__global__ void __launch_bounds__(512) moeprep_kernel(""", """__global__ void __launch_bounds__(512, 3) moeprep_kernel(""")
src = src.replace("muse_layer_v91", "muse_layer_v94")
open(sys.argv[2], "w").write(src)
print("ok")
