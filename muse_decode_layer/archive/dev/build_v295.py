"""v295 = v294 + bnd6: the T > 32 residual boundaries on a register-only row kernel (one token row per CTA, direct
vectorized loads, one 4-moment block reduction; the branch rows dropped from L2 after their read; the attention counters
zeroed by the second call as bnd5 did). Knob _BND6 (env MUSE_BND6, default 1), _BND6_NT threads per row (512 / 1024).
usage: python dev/build_v295.py   (reads sub_v294.py, writes sub_v295.py)"""
SRC, OUT = "sub_v294.py", "sub_v295.py"
s = open(SRC).read()
k6 = open("dev/mb/bnd6.cu").read().split("#include <stdint.h>\n", 1)[1]


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


# kernel: add discard of the branch rows + zeroing of zp (as bnd5)
k6 = k6.replace("        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float eps_b, float eps_s) {",
                "        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float eps_b, float eps_s,\n"
                "        float4* __restrict__ zp, int zn4, int disc) {")
k6 = k6.replace("""    if (lane == 0) { red[warp][0] = m0; red[warp][1] = m1; red[warp][2] = m2; red[warp][3] = m3; }
    __syncthreads();
""", """    if (lane == 0) { red[warp][0] = m0; red[warp][1] = m1; red[warp][2] = m2; red[warp][3] = m3; }
    __syncthreads();   // every thread has consumed its branch loads (the moments above)
    if (disc) {   // the branch rows are dead after this kernel: drop them from L2 unwritten (one 128-B line per thread)
        const char* br = (const char*)b_ + (size_t)t * nb * (BF ? 2 : 4);
        for (int o = tid * 128; o < nb * (BF ? 2 : 4); o += NT * 128) asm volatile("discard.global.L2 [%0], 128;" :: "l"(br + o) : "memory");
    }
""")
assert "discard.global.L2" in k6 and k6.index("discard.global.L2") > k6.index("red[warp][0] = m0")
k6 = k6.rstrip().rstrip("}") + """    for (int i = t * NT + tid; i < zn4; i += gridDim.x * NT) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
"""
launcher = r'''
void bnd6(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc,
          int64_t nt) {
    const int T = s.size(0), nb = (int)b.size(1);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    const float* gbp = use_gb ? gb.data_ptr<float>() : (const float*)nullptr;
    float4* zp = (float4*)zb.data_ptr();
    const int zn4 = (int)(zb.numel() / 4);
    const bool bfb = b.scalar_type() == at::kBFloat16;
#define BND6_LAUNCH(N, B) launch_pdl(bnd6_kernel<N, B>, dim3(T), dim3(N), 0, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), \
        alpha.data_ptr<float>(), beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), \
        (float)eps_b, (float)eps_s, zp, zn4, (int)disc)
    if (nt == 1024) { if (bfb) BND6_LAUNCH(1024, true); else BND6_LAUNCH(1024, false); }
    else { if (bfb) BND6_LAUNCH(512, true); else BND6_LAUNCH(512, false); }
#undef BND6_LAUNCH
}
'''
anchor = "void bnd4z(torch::Tensor Y, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,\n           torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, torch::Tensor ss, torch::Tensor wts,\n           torch::Tensor ids, torch::Tensor ls, torch::Tensor z) {"
rep(anchor, "// v295: bnd6 (T > 32 boundaries, register-only rows)\n" + k6 + launcher + "\n" + anchor)
decl = ("void bnd6(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,\n"
        "          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc,\n"
        "          int64_t nt);\n")
rep("torch::Tensor lts_words(torch::Tensor words, int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt);\n",
    "torch::Tensor lts_words(torch::Tensor words, int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt);\n" + decl)
rep('"lc_edge", "wgemmz", "bnd4z", "lts_words"]', '"lc_edge", "wgemmz", "bnd4z", "lts_words", "bnd6"]')
rep('_ext = load_inline("muse_layer_v293", ', '_ext = load_inline("muse_layer_v295", ')
# knobs + call sites
rep("_XMOE_MINT = int(", "_BND6 = int(os.environ.get(\"MUSE_BND6\", \"1\"))   # v295: T > 32 boundaries on bnd6\n"
    "_BND6_NT = int(os.environ.get(\"MUSE_BND6_NT\", \"1024\"))   # v295: bnd6 threads per row\n_BND6_MAXT = int(os.environ.get(\"MUSE_BND6_MAXT\", \"192\"))   # v295: bnd6 up to this T (bnd5 above: equal at 256)\n_XMOE_MINT = int(")
old1 = """        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))"""
new1 = """        if _BND6 and T <= _BND6_MAXT:   # v295
            ext.bnd6(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1,
                     _BND6_NT)
        else:
            ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))"""
rep(old1, new1)
old2 = """        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)"""
new2 = """        if _BND6 and T <= _BND6_MAXT:   # v295
            ext.bnd6(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 0,
                     _BND6_NT)
        else:
            ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)"""
rep(old2, new2)
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
