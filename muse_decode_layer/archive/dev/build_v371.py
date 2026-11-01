"""v371 = v369 + B7G: bnd7 (T > 32 boundaries) loads gnext as its bf16 source (1 + w, exact) in pass 1, before the block
reduction, instead of an fp32 load after it (one dependent L2 round trip less per token row). Knob _B7G (nt flag bit 18).
usage: python3 dev/build_v371.py sub_v369.py sub_v371.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp("""template <int NT, int RPC, bool BF>
__global__ void __launch_bounds__(NT, NT == 512 ? 2 : 1) bnd7_kernel(""",
   """template <int NT, int RPC, bool BF, bool GP = false>
__global__ void __launch_bounds__(NT, NT == 512 ? 2 : 1) bnd7_kernel(""")
rp("""    float m[4 * RPC];
    #pragma unroll
    for (int i = 0; i < 4 * RPC; i++) m[i] = 0.f;
    #pragma unroll
    for (int q = 0; q < NC; q++) {   // sv <- alpha * s, bv <- beta * b' (b' = b * gb): pass 2 needs no alpha / beta reload""",
   """    uint2 gnw[GP ? NC : 1];   // v371: gnext's bf16 source, loaded before the reduction
    if constexpr (GP) {
        #pragma unroll
        for (int q = 0; q < NC; q++) gnw[q] = __ldg((const uint2*)((const __nv_bfloat16*)gnext + (tid + q * NT) * 4));
    }
    float m[4 * RPC];
    #pragma unroll
    for (int i = 0; i < 4 * RPC; i++) m[i] = 0.f;
    #pragma unroll
    for (int q = 0; q < NC; q++) {   // sv <- alpha * s, bv <- beta * b' (b' = b * gb): pass 2 needs no alpha / beta reload""")
rp("""        const int e = (tid + q * NT) * 4;
        const float4 gn = __ldg((const float4*)(gnext + e));
        #pragma unroll
        for (int r = 0; r < RPC; r++) {
            const int t = t0 + r;
            if (RPC > 1 && t >= T) break;""",
   """        const int e = (tid + q * NT) * 4;
        float4 gn;
        if constexpr (GP) {
            const float2 a_ = __bfloat1622float2(*(const __nv_bfloat162*)&gnw[q].x), c_ = __bfloat1622float2(*(const __nv_bfloat162*)&gnw[q].y);
            gn = make_float4(1.f + a_.x, 1.f + a_.y, 1.f + c_.x, 1.f + c_.y);
        } else gn = __ldg((const float4*)(gnext + e));
        #pragma unroll
        for (int r = 0; r < RPC; r++) {
            const int t = t0 + r;
            if (RPC > 1 && t >= T) break;""")
rp("""    const int rpc = nt >= 2048 ? 2 : 1;   // nt 2048: 1024 threads x 2 tokens per CTA
#define BND7_LAUNCH(N, R) { auto k = bfb ? bnd7_kernel<N, R, true> : bnd7_kernel<N, R, false>; \\
        launch_pdl(k, dim3((T + R - 1) / R), dim3(N), 0, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(), \\
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4); }""",
   """    const bool gp = (nt >> 18) & 1;   // v371: gnext = bf16 norm weight (1 + w), prefetched in pass 1
    nt &= 0xFFFF;
    TORCH_CHECK(!gp || gnext.scalar_type() == at::kBFloat16, "bnd7 gp: bf16 gnext");
    const int rpc = nt >= 2048 ? 2 : 1;   // nt 2048: 1024 threads x 2 tokens per CTA
#define BND7_LAUNCH(N, R) { auto k = gp ? (bfb ? bnd7_kernel<N, R, true, true> : bnd7_kernel<N, R, false, true>) \\
                                        : (bfb ? bnd7_kernel<N, R, true> : bnd7_kernel<N, R, false>); \\
        launch_pdl(k, dim3((T + R - 1) / R), dim3(N), 0, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(), \\
                   beta.data_ptr<float>(), (const float*)gnext.data_ptr(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4); }""")
rp("""            ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T))""",
   """            ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["wpre_bf"] if _B7G else st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T) | ((1 << 18) if _B7G else 0))""")
rp("""            ext.bnd7(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T))""",
   """            ext.bnd7(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["wnext_bf"] if _B7G else st["g_next"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T) | ((1 << 18) if _B7G else 0))""")
rp("""    st["a1"], st["b1"] = _residual_coefficients(weights["attn_residual_gate"])
""", """    st["a1"], st["b1"] = _residual_coefficients(weights["attn_residual_gate"])
    st["wpre_bf"], st["wnext_bf"] = weights["pre_ffn_norm"].contiguous(), weights["next_pre_attn_norm"].contiguous()   # v371
""")
rp('_YTOK = int(os.environ.get("MUSE_YTOK", "1"))', '_B7G = int(os.environ.get("MUSE_B7G", "1"))   # v371: bnd7 gnext from bf16, prefetched in pass 1\n_YTOK = int(os.environ.get("MUSE_YTOK", "1"))')
open(out, "w").write(s)
print("wrote", out, len(s))
