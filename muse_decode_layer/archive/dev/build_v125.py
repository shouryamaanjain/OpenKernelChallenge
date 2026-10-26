"""v125 = v124 + bndt: residual boundaries for T > 32 (boundary1 / boundary2 replacements): one 1024-thread CTA per TPC
tokens (TPC = 2 when T > 132: one wave on 132 SMs), every thread 8 features of each of its CTA's tokens; the per-feature
constants are loaded once per CTA and reused for its tokens; the four moments |b'|^2, |a s|^2, <a s, b b'>, |b b'|^2 of
every token in ONE block reduction (2 barriers, vs 4 in boundary1/2). ncu (H100, T=256, boundary1): stalls long-scoreboard
2023, barrier 1602, drain 1212, lg_throttle 1163 cycles per warp; 1 CTA/SM, 2 waves."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v124.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v125.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v125"
src = open(SRC).read()


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


KERN = r'''
// ---------------------------------------------------------------------------------------------
// Residual boundary for T > 32: s_out = alpha*s + beta*rms(b*gb, eps_b) ; h_out = bf16(rms(s_out, eps_s) * gnext).
// One CTA (1024 threads x 8 features) per TPC tokens; constants loaded once per CTA; the four moments of each token
// (|b'|^2, |alpha s|^2, <alpha s, beta b'>, |beta b'|^2) in one block reduction; |s_out|^2 = m1 + 2 rb m2 + rb^2 m3.
// ---------------------------------------------------------------------------------------------
template <int TPC>
__global__ void __launch_bounds__(1024, 1) bndt_kernel(
        const float* __restrict__ b, int nb, const float* __restrict__ gb, const float* __restrict__ s,
        const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gnext,
        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
        float4* __restrict__ zp, int zn4, int disc) {
    __shared__ float wred[32][TPC * 4];
    __shared__ float tot[TPC * 4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int t0 = blockIdx.x * TPC;
    const int e = tid * 8;
    float al[8], be[8], gv[8], sv[TPC][8], bv[TPC][8];
    *(float4*)&al[0] = __ldg((const float4*)(alpha + e)); *(float4*)&al[4] = __ldg((const float4*)(alpha + e + 4));
    *(float4*)&be[0] = __ldg((const float4*)(beta + e)); *(float4*)&be[4] = __ldg((const float4*)(beta + e + 4));
    if (gb) { *(float4*)&gv[0] = __ldg((const float4*)(gb + e)); *(float4*)&gv[4] = __ldg((const float4*)(gb + e + 4)); }
    else {
        #pragma unroll
        for (int k = 0; k < 8; k++) gv[k] = 1.f;
    }
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j < T) {
            const float* sr = s + (size_t)(t0 + j) * 8192 + e;
            *(float4*)&sv[j][0] = __ldcg((const float4*)sr); *(float4*)&sv[j][4] = __ldcg((const float4*)(sr + 4));
        } else {
            #pragma unroll
            for (int k = 0; k < 8; k++) sv[j][k] = 0.f;
        }
    }
    PDL_WAIT(); PDL_TRIGGER();
    const bool hb = e < nb;
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j < T && hb) {
            const float* br = b + (size_t)(t0 + j) * nb + e;
            *(float4*)&bv[j][0] = __ldcg((const float4*)br); *(float4*)&bv[j][4] = __ldcg((const float4*)(br + 4));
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
    if (disc == 1 && hb && (tid & 3) == 0) {   // the previous kernel's output rows are dead: no write-back
        #pragma unroll
        for (int j = 0; j < TPC; j++)
            if (t0 + j < T) asm volatile("discard.global.L2 [%0], 128;" :: "l"(b + (size_t)(t0 + j) * nb + e) : "memory");
    }
    if (warp == 0) {
        #pragma unroll
        for (int i = 0; i < TPC * 4; i++) {
            float v = wred[lane][i];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) tot[i] = v;
        }
    }
    __syncthreads();
    float gn[8];
    *(float4*)&gn[0] = __ldg((const float4*)(gnext + e)); *(float4*)&gn[4] = __ldg((const float4*)(gnext + e + 4));
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j >= T) break;
        const float rb = rsqrtf(tot[4 * j] * (1.f / 8192.f) + eps_b);
        const float rs = rsqrtf((tot[4 * j + 1] + 2.f * rb * tot[4 * j + 2] + rb * rb * tot[4 * j + 3]) * (1.f / 8192.f) + eps_s);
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
    for (int i = blockIdx.x * 1024 + tid; i < zn4; i += gridDim.x * 1024) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
void bndt(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc) {
    const int T = s.size(0);
    const int tpc = T > 132 ? 2 : 1;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    const float* gbp = use_gb ? gb.data_ptr<float>() : (const float*)nullptr;
    __nv_bfloat16* hp = (__nv_bfloat16*)h_out.data_ptr();
    float4* zp = (float4*)zb.data_ptr();
    const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);
    if (tpc == 2)
        launch_pdl(bndt_kernel<2>, dim3((T + 1) / 2), dim3(1024), 0, st, b.data_ptr<float>(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc);
    else
        launch_pdl(bndt_kernel<1>, dim3(T), dim3(1024), 0, st, b.data_ptr<float>(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc);
}
'''

anchor = "void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,\n          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc) {"
i = src.index(anchor)
src = src[:i] + KERN.lstrip("\n") + "\n" + src[i:]
src = rep(src, """void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
\"\"\"""", """void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
void bndt(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
\"\"\"""")
src = rep(src, '''"boundary_mc", "bnd4", "lts_run"],''', '''"boundary_mc", "bnd4", "bndt", "lts_run"],''')
src = rep(src, """    else:
        ext.boundary1(a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h)""",
          """    elif _BNDT:
        ext.bndt(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1)
    else:
        ext.boundary1(a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h)""")
src = rep(src, """    else:
        ext.boundary2(f, s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid, ws0)""",
          """    elif _BNDT:
        ext.bndt(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 0)
    else:
        ext.boundary2(f, s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid, ws0)""")
src = rep(src, "_ODELAY = 0   #", "_BNDT = 1     # T > 32 residual boundaries: bndt (0: boundary1 / boundary2)\n_ODELAY = 0   #")
src = re.sub(r'"muse_layer_v124(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
