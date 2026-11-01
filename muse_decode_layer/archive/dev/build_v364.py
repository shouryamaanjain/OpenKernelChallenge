"""v364 = v363 + B7H: bnd7 (T > 32 boundaries) reads its per-column vectors from their bf16 sources (the residual gate ->
alpha / beta with the reference's own formula, 1 + w for the norm gains) instead of the precomputed fp32 vectors: 48 KB
instead of 128 KB of vector loads per CTA (boundary 2; 32 vs 96 KB boundary 1). Knob _B7H (1 = on; nt flag bit 17).
usage: python3 dev/build_v364.py sub_v363.py sub_v364.py"""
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
   """DEV float4 b7_bf4(const void* p, int e) {   // v364: 4 bf16 -> 4 floats
    const uint2 u = __ldg((const uint2*)((const __nv_bfloat16*)p + e));
    const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&u.x), c = __bfloat1622float2(*(const __nv_bfloat162*)&u.y);
    return make_float4(a.x, a.y, c.x, c.y);
}
DEV void b7_res(float g, float& al, float& be) {   // the reference's residual_coefficients on one gate value
    const float w = g / 0.3f;
    be = 1.f / (1.f + expf(-w));
    al = sqrtf(fmaxf((1.f / (1.f + expf(w))) * (1.f + be), 1e-3f));
}
template <int NT, int RPC, bool BF, int HV = 0>
__global__ void __launch_bounds__(NT, NT == 512 ? 2 : 1) bnd7_kernel(""")
rp("""        float4 g = make_float4(1.f, 1.f, 1.f, 1.f);
        if (gb) g = __ldg((const float4*)(gb + e));
        const float4 al = __ldg((const float4*)(alpha + e)), be = __ldg((const float4*)(beta + e));""",
   """        float4 g = make_float4(1.f, 1.f, 1.f, 1.f);
        float4 al, be;
        if constexpr (HV == 1) {   // v364: alpha = the bf16 residual gate, gb / gnext = bf16 norm weights (1 + w) -- LOSES (per-row expf)
            if (gb) { g = b7_bf4(gb, e); g.x += 1.f; g.y += 1.f; g.z += 1.f; g.w += 1.f; }
            const float4 gw = b7_bf4(alpha, e);
            b7_res(gw.x, al.x, be.x); b7_res(gw.y, al.y, be.y); b7_res(gw.z, al.z, be.z); b7_res(gw.w, al.w, be.w);
        } else if constexpr (HV == 2) {   // v364b: only the norm gains from bf16 (1 + w), alpha / beta fp32
            if (gb) { g = b7_bf4(gb, e); g.x += 1.f; g.y += 1.f; g.z += 1.f; g.w += 1.f; }
            al = __ldg((const float4*)(alpha + e)); be = __ldg((const float4*)(beta + e));
        } else {
            if (gb) g = __ldg((const float4*)(gb + e));
            al = __ldg((const float4*)(alpha + e)); be = __ldg((const float4*)(beta + e));
        }""")
rp("""        const int e = (tid + q * NT) * 4;
        const float4 gn = __ldg((const float4*)(gnext + e));
        #pragma unroll
        for (int r = 0; r < RPC; r++) {
            const int t = t0 + r;
            if (RPC > 1 && t >= T) break;""",
   """        const int e = (tid + q * NT) * 4;
        float4 gn;
        if constexpr (HV != 0) { gn = b7_bf4(gnext, e); gn.x += 1.f; gn.y += 1.f; gn.z += 1.f; gn.w += 1.f; }
        else gn = __ldg((const float4*)(gnext + e));
        #pragma unroll
        for (int r = 0; r < RPC; r++) {
            const int t = t0 + r;
            if (RPC > 1 && t >= T) break;""")
rp("""    const float* gbp = use_gb ? gb.data_ptr<float>() : (const float*)nullptr;
    __nv_bfloat16* hp = (__nv_bfloat16*)h_out.data_ptr();
    float4* zp = (float4*)zb.data_ptr();
    const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);
    const bool bfb = b.scalar_type() == at::kBFloat16;
    TORCH_CHECK(nb % 4 == 0 && nb <= 8192, "bnd7: branch width");
    const int rpc = nt >= 2048 ? 2 : 1;   // nt 2048: 1024 threads x 2 tokens per CTA
#define BND7_LAUNCH(N, R) { auto k = bfb ? bnd7_kernel<N, R, true> : bnd7_kernel<N, R, false>; \\
        launch_pdl(k, dim3((T + R - 1) / R), dim3(N), 0, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(), \\
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4); }""",
   """    const int hv = (nt >> 17) & 3;   // v364: 1 = bf16 vector sources (alpha = residual gate), 2 = bf16 norm gains only
    nt &= 0xFFFF;
    TORCH_CHECK(!hv || ((hv == 2 || alpha.scalar_type() == at::kBFloat16) && gnext.scalar_type() == at::kBFloat16 && (!use_gb || gb.scalar_type() == at::kBFloat16)), "bnd7 hv: bf16 vectors");
    const float* gbp = use_gb ? (const float*)gb.data_ptr() : (const float*)nullptr;
    __nv_bfloat16* hp = (__nv_bfloat16*)h_out.data_ptr();
    float4* zp = (float4*)zb.data_ptr();
    const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);
    const bool bfb = b.scalar_type() == at::kBFloat16;
    TORCH_CHECK(nb % 4 == 0 && nb <= 8192, "bnd7: branch width");
    const int rpc = nt >= 2048 ? 2 : 1;   // nt 2048: 1024 threads x 2 tokens per CTA
#define BND7_LAUNCH(N, R) { auto k = hv == 1 ? (bfb ? bnd7_kernel<N, R, true, 1> : bnd7_kernel<N, R, false, 1>) \\
                               : hv == 2 ? (bfb ? bnd7_kernel<N, R, true, 2> : bnd7_kernel<N, R, false, 2>) \\
                                         : (bfb ? bnd7_kernel<N, R, true> : bnd7_kernel<N, R, false>); \\
        launch_pdl(k, dim3((T + R - 1) / R), dim3(N), 0, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), (const float*)alpha.data_ptr(), \\
                   (const float*)beta.data_ptr(), (const float*)gnext.data_ptr(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4); }""")
rp("""            ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T))""",
   """            if _B7H == 2:   # v364b: bf16 norm gains only (alpha / beta fp32)
                ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["wpre_bf"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T) | (2 << 17))
            elif _B7H:   # v364: bf16 vector sources
                ext.bnd7(a, a, 0, data["stream"], st["g1_bf"], st["g1_bf"], st["wpre_bf"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T) | (1 << 17))
            else:
                ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T))""")
rp("""            ext.bnd7(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T))""",
   """            if _B7H == 2:   # v364b: bf16 norm gains only (alpha / beta fp32)
                ext.bnd7(f, st["wpost_bf"], 1, s1, st["a2"], st["b2"], st["wnext_bf"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T) | (2 << 17))
            elif _B7H:   # v364: bf16 vector sources
                ext.bnd7(f, st["wpost_bf"], 1, s1, st["g2_bf"], st["g2_bf"], st["wnext_bf"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T) | (1 << 17))
            else:
                ext.bnd7(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T))""")
rp("""    st["a1"], st["b1"] = _residual_coefficients(weights["attn_residual_gate"])
""", """    st["a1"], st["b1"] = _residual_coefficients(weights["attn_residual_gate"])
    st["g1_bf"], st["g2_bf"] = weights["attn_residual_gate"].contiguous(), weights["ffn_residual_gate"].contiguous()   # v364
    st["wpre_bf"], st["wpost_bf"] = weights["pre_ffn_norm"].contiguous(), weights["post_ffn_norm"].contiguous()
    st["wnext_bf"] = weights["next_pre_attn_norm"].contiguous()
""")
rp('_YTOK = int(os.environ.get("MUSE_YTOK", "1"))   # v363: token-major ybuf, lfin rows from topk_ids (no posg round trip)\n',
   '_YTOK = int(os.environ.get("MUSE_YTOK", "1"))   # v363: token-major ybuf, lfin rows from topk_ids (no posg round trip)\n'
   '_B7H = int(os.environ.get("MUSE_B7H", "2"))   # v364: bnd7 vectors from bf16 sources (1: gate -> alpha / beta + 1 + w: LOSES; 2: 1 + w gains only)\n')
open(out, "w").write(s)
print("wrote", out, len(s))
