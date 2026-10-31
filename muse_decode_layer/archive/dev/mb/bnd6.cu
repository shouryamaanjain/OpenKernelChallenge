// bnd6: T > 32 residual boundary, one token row per CTA, registers only (no shared-memory staging).
// out: s_out = alpha * s + beta * rms(b * gb) ; h_out = bf16(rms(s_out) * gnext)   (single 4-moment reduction)
#include <cuda_bf16.h>
#include <stdint.h>
template <int NT, bool BF>
__global__ void __launch_bounds__(NT) bnd6_kernel(
        const void* __restrict__ b_, int nb, const float* __restrict__ gb, const float* __restrict__ s,
        const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gnext,
        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float eps_b, float eps_s) {
    constexpr int PER = 8192 / NT;           // elements per thread (8 or 16)
    constexpr int NQ = PER / 4;              // float4 groups per thread
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float red[NT / 32][4];
    __shared__ float tot[4];
    float4 sv[NQ], bv[NQ];
    const float* srow = s + (size_t)t * 8192;
    #pragma unroll
    for (int q = 0; q < NQ; q++) sv[q] = __ldcs((const float4*)(srow + q * (NT * 4) + tid * 4));   // the stream: input, read once
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #pragma unroll
    for (int q = 0; q < NQ; q++) {
        const int e = q * (NT * 4) + tid * 4;
        if (e < nb) {
            if constexpr (BF) {
                const uint2 u = __ldcs((const uint2*)((const __nv_bfloat16*)b_ + (size_t)t * nb + e));
                const float2 lo = __bfloat1622float2(*(const __nv_bfloat162*)&u.x), hi = __bfloat1622float2(*(const __nv_bfloat162*)&u.y);
                bv[q] = make_float4(lo.x, lo.y, hi.x, hi.y);
            } else {
                bv[q] = __ldcs((const float4*)((const float*)b_ + (size_t)t * nb + e));
            }
            if (gb) {
                const float4 g = __ldg((const float4*)(gb + e));
                bv[q].x *= g.x; bv[q].y *= g.y; bv[q].z *= g.z; bv[q].w *= g.w;
            }
        } else {
            bv[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
    #pragma unroll
    for (int q = 0; q < NQ; q++) {
        const int e = q * (NT * 4) + tid * 4;
        const float4 al = __ldg((const float4*)(alpha + e)), be = __ldg((const float4*)(beta + e));
        const float a4[4] = {al.x * sv[q].x, al.y * sv[q].y, al.z * sv[q].z, al.w * sv[q].w};
        const float b4[4] = {bv[q].x, bv[q].y, bv[q].z, bv[q].w};
        const float c4[4] = {be.x * bv[q].x, be.y * bv[q].y, be.z * bv[q].z, be.w * bv[q].w};
        #pragma unroll
        for (int k = 0; k < 4; k++) { m0 += b4[k] * b4[k]; m1 += a4[k] * a4[k]; m2 += a4[k] * c4[k]; m3 += c4[k] * c4[k]; }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) {
        m0 += __shfl_xor_sync(0xffffffffu, m0, o); m1 += __shfl_xor_sync(0xffffffffu, m1, o);
        m2 += __shfl_xor_sync(0xffffffffu, m2, o); m3 += __shfl_xor_sync(0xffffffffu, m3, o);
    }
    if (lane == 0) { red[warp][0] = m0; red[warp][1] = m1; red[warp][2] = m2; red[warp][3] = m3; }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float v = lane < NT / 32 ? red[lane][i] : 0.f;
            #pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) tot[i] = v;
        }
    }
    __syncthreads();
    const float rb = rsqrtf(tot[0] * (1.f / 8192.f) + eps_b);
    const float rs = rsqrtf((tot[1] + 2.f * rb * tot[2] + rb * rb * tot[3]) * (1.f / 8192.f) + eps_s);
    float* so = s_out + (size_t)t * 8192;
    __nv_bfloat16* ho = h_out + (size_t)t * 8192;
    #pragma unroll
    for (int q = 0; q < NQ; q++) {
        const int e = q * (NT * 4) + tid * 4;
        const float4 al = __ldg((const float4*)(alpha + e)), be = __ldg((const float4*)(beta + e)), gn = __ldg((const float4*)(gnext + e));
        float4 o;
        o.x = al.x * sv[q].x + be.x * bv[q].x * rb; o.y = al.y * sv[q].y + be.y * bv[q].y * rb;
        o.z = al.z * sv[q].z + be.z * bv[q].z * rb; o.w = al.w * sv[q].w + be.w * bv[q].w * rb;
        *(float4*)(so + e) = o;
        __align__(8) __nv_bfloat162 hv[2];
        hv[0] = __floats2bfloat162_rn(o.x * rs * gn.x, o.y * rs * gn.y);
        hv[1] = __floats2bfloat162_rn(o.z * rs * gn.z, o.w * rs * gn.w);
        *(uint2*)(ho + e) = *(uint2*)hv;
    }
}
