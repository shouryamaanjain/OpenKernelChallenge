"""v405 = v404 + S1R: at 32 < T <= 264 (bnd7 boundaries) the first boundary no longer stores s1 (T x 32 KB fp32): it
stores the per-token RMS factor rb (T floats, in s1's first T slots) and the second boundary rebuilds
s1 = fma(a * beta1, rb, s * alpha1) in its pre-wait prologue from the input stream, the bf16 attention-branch output a,
alpha1 / beta1 (same FMA order in both kernels -> bit-identical s1). -T x 32 KB of writes on the first boundary's
critical path (and fewer dirty lines written back during the pooler GEMM), +T x 16 KB of reads before the second one's
PDL wait. Knob _S1R (1).
usage: python dev/build_v405.py sub_v404.py sub_v405.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


s = rep(s, """template <int NT, int RPC, bool BF>
__global__ void __launch_bounds__(NT, NT == 512 ? 2 : 1) bnd7_kernel(
const void* __restrict__ b_, int nb, const float* __restrict__ gb, const float* __restrict__ s,
const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gnext,
float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
float4* __restrict__ zp, int zn4) {""", """template <int NT, int RPC, bool BF, int MODE>
__global__ void __launch_bounds__(NT, NT == 512 ? 2 : 1) bnd7_kernel(
const void* __restrict__ b_, int nb, const float* __restrict__ gb, const float* __restrict__ s,
const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gnext,
float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
float4* __restrict__ zp, int zn4, const float* __restrict__ s0, const float* __restrict__ a1,
const float* __restrict__ al1, const float* __restrict__ be1) {""")
s = rep(s, """for (int r = 0; r < RPC; r++) {
const int t = min(t0 + r, T - 1);
#pragma unroll
for (int q = 0; q < NC; q++) sv[r][q] = __ldg((const float4*)(s + (size_t)t * 8192) + tid + q * NT);
}
PDL_WAIT(); PDL_TRIGGER();""", """for (int r = 0; r < RPC; r++) {
const int t = min(t0 + r, T - 1);
if constexpr (MODE == 2) {
const float rb1 = __ldg(s + t);
#pragma unroll
for (int q = 0; q < NC; q++) {
const int e = (tid + q * NT) * 4;
float4 x = __ldg((const float4*)(s0 + (size_t)t * 8192) + tid + q * NT);
float4 y = ldb<true>(a1 + (size_t)t * 4096, e);
const float4 al = __ldg((const float4*)(al1 + e)), be = __ldg((const float4*)(be1 + e));
x.x *= al.x; x.y *= al.y; x.z *= al.z; x.w *= al.w;
y.x *= be.x; y.y *= be.y; y.z *= be.z; y.w *= be.w;
sv[r][q] = make_float4(__fmaf_rn(y.x, rb1, x.x), __fmaf_rn(y.y, rb1, x.y), __fmaf_rn(y.z, rb1, x.z), __fmaf_rn(y.w, rb1, x.w));
}
} else {
#pragma unroll
for (int q = 0; q < NC; q++) sv[r][q] = __ldg((const float4*)(s + (size_t)t * 8192) + tid + q * NT);
}
}
PDL_WAIT(); PDL_TRIGGER();""")
s = rep(s, """float4 o;
o.x = sv[r][q].x + bv[r][q].x * rb[r]; o.y = sv[r][q].y + bv[r][q].y * rb[r];
o.z = sv[r][q].z + bv[r][q].z * rb[r]; o.w = sv[r][q].w + bv[r][q].w * rb[r];
*(float4*)(s_out + (size_t)t * 8192 + e) = o;""", """float4 o;
if constexpr (MODE == 1) {
o = make_float4(__fmaf_rn(bv[r][q].x, rb[r], sv[r][q].x), __fmaf_rn(bv[r][q].y, rb[r], sv[r][q].y),
__fmaf_rn(bv[r][q].z, rb[r], sv[r][q].z), __fmaf_rn(bv[r][q].w, rb[r], sv[r][q].w));
if (tid == 0 && q == 0) s_out[t] = rb[r];
} else {
o.x = sv[r][q].x + bv[r][q].x * rb[r]; o.y = sv[r][q].y + bv[r][q].y * rb[r];
o.z = sv[r][q].z + bv[r][q].z * rb[r]; o.w = sv[r][q].w + bv[r][q].w * rb[r];
*(float4*)(s_out + (size_t)t * 8192 + e) = o;
}""")
# host: mode + recompute sources
s = rep(s, """void bnd7(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t nt) {
const int T = s.size(0);""", """void bnd7(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t nt,
int64_t mode, torch::Tensor s0, torch::Tensor a1, torch::Tensor al1, torch::Tensor be1) {
const int T = h_out.size(0);
TORCH_CHECK(mode != 2 || a1.scalar_type() == at::kBFloat16, "bnd7 S1R: bf16 attention branch");""")
s = rep(s, """#define BND7_LAUNCH(N, R) { auto k = bfb ? bnd7_kernel<N, R, true> : bnd7_kernel<N, R, false>; \\
launch_pdl(k, dim3((T + R - 1) / R), dim3(N), 0, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(), \\
beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4); }""",
"""#define BND7_LAUNCH(N, R) { auto k = mode == 1 ? (bfb ? bnd7_kernel<N, R, true, 1> : bnd7_kernel<N, R, false, 1>) : mode == 2 ? (bfb ? bnd7_kernel<N, R, true, 2> : bnd7_kernel<N, R, false, 2>) : (bfb ? bnd7_kernel<N, R, true, 0> : bnd7_kernel<N, R, false, 0>); \\
launch_pdl(k, dim3((T + R - 1) / R), dim3(N), 0, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(), \\
beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, \\
mode == 2 ? s0.data_ptr<float>() : (const float*)nullptr, mode == 2 ? (const float*)a1.data_ptr() : (const float*)nullptr, \\
mode == 2 ? al1.data_ptr<float>() : (const float*)nullptr, mode == 2 ? be1.data_ptr<float>() : (const float*)nullptr); }""")
s = rep(s, """void bnd7(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t nt);""",
"""void bnd7(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t nt,
          int64_t mode, torch::Tensor s0, torch::Tensor a1, torch::Tensor al1, torch::Tensor be1);""")
# python call sites
s = rep(s, """            ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T))""",
        """            s1r = bool(_S1R and a.dtype == torch.bfloat16)
            ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T),
                     1 if s1r else 0, st["nozb"][:0], st["nozb"][:0], st["nozb"][:0], st["nozb"][:0])""")
s = rep(s, """            ext.bnd7(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T))""",
        """            ext.bnd7(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T),
                     2 if s1r else 0, data["stream"], a, st["a1"], st["b1"])""")
s = rep(s, "    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)\n",
        "    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)\n    s1r = False\n")
s = rep(s, '_BND7 = int(os.environ.get("MUSE_BND7", "1"))\n',
        '_BND7 = int(os.environ.get("MUSE_BND7", "1"))\n_S1R = int(os.environ.get("MUSE_S1R", "1"))   # v405: bnd7 #2 rebuilds s1 (bnd7 #1 stores rb only)\n')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
