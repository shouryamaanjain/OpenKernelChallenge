"""sub_v47 = sub_v46 + wgemm / wgemmc for 32 < T <= 256 (token tiles TN = 64 / 128 / 256) in place of cuBLAS: the
T <= 32 schedule (stream-K units, red.add flushes, 12-bit compressed qkv / pooler+router) at verify sizes."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v46.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v47.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


def ss_struct(n):
    nd = n // 2
    outs = ", ".join(f"%{i}" for i in range(nd))
    cons = ", ".join(f"R4({i})" for i in range(0, nd, 4))
    return (f"template <> struct WGS<{n}> {{\n"
            f"    static DEV void mma(float* d, uint64_t a, uint64_t b) {{\n"
            f"        asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n\"\n"
            f"            \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, %{nd}, %{nd + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n"
            f"            : {cons} : \"l\"(a), \"l\"(b));\n"
            f"    }}\n}};\n")


def rs_func(n):
    nd = n // 2
    outs = ", ".join(f"%{i}" for i in range(nd))
    cons = ", ".join(f"R4({i})" for i in range(0, nd, 4))
    return (f"DEV void wgmma_rs{n}(float* d, const uint32_t (&a)[4], uint64_t desc) {{\n"
            f"    asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n\"\n"
            f"        \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{%{nd},%{nd + 1},%{nd + 2},%{nd + 3}}}, %{nd + 4}, p, 1, 1, 0;\\n}}\\n\"\n"
            f"        : {cons} : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc));\n"
            f"}}\n")


# 1. SS wgmma for N = 64 / 128 / 256 (after WGS<32>)
anchor = "template <int TN, int S>\n__global__ void __launch_bounds__(288, 1)\nwgemm_kernel("
rep(anchor, ss_struct(64) + ss_struct(128) + ss_struct(256) + anchor)
# 2. RS wgmma for N = 64 / 128 / 256 and the dispatch
rep("""template <int TN> DEV void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t desc) {
    if constexpr (TN == 8) wgmma_n8(d, a[0], a[1], a[2], a[3], desc);
    else if constexpr (TN == 16) wgmma_n16(d, a[0], a[1], a[2], a[3], desc);
    else if constexpr (TN == 24) wgmma_n24(d, a[0], a[1], a[2], a[3], desc);
    else wgmma_n32(d, a[0], a[1], a[2], a[3], desc);
}""", rs_func(64) + rs_func(128) + rs_func(256) + """template <int TN> DEV void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t desc) {
    if constexpr (TN == 8) wgmma_n8(d, a[0], a[1], a[2], a[3], desc);
    else if constexpr (TN == 16) wgmma_n16(d, a[0], a[1], a[2], a[3], desc);
    else if constexpr (TN == 24) wgmma_n24(d, a[0], a[1], a[2], a[3], desc);
    else if constexpr (TN == 32) wgmma_n32(d, a[0], a[1], a[2], a[3], desc);
    else if constexpr (TN == 64) wgmma_rs64(d, a, desc);
    else if constexpr (TN == 128) wgmma_rs128(d, a, desc);
    else wgmma_rs256(d, a, desc);
}""")
# 3. escapes: no per-token register array for big tiles
rep("""        const float dv = wv - vv;
        float xv[TN];
        #pragma unroll
        for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(x[(size_t)t * K + k]) : 0.f;
        #pragma unroll
        for (int t = 0; t < TN; t++)
            if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);""",
"""        const float dv = wv - vv;
        if constexpr (TN <= 32) {
            float xv[TN];
            #pragma unroll
            for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(x[(size_t)t * K + k]) : 0.f;
            #pragma unroll
            for (int t = 0; t < TN; t++)
                if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);
        } else {
            #pragma unroll 8
            for (int t = 0; t < T; t++) red_add(o + (size_t)t * ld + r2, dv * __bfloat162float(x[(size_t)t * K + k]));
        }""")
# 4. host dispatch: token tiles up to 256 (stage counts keep the ring near 190 KB)
rep("""    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
    if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);""",
"""    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : T <= 32 ? 32 : T <= 64 ? 64 : T <= 128 ? 128 : 256;
    TORCH_CHECK(T <= 256, "wgemm: T > 256");
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
    if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 32) wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 64) wgemm_launch<64, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 128) wgemm_launch<128, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemm_launch<256, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);""")
rep("""    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
    if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""",
"""    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : T <= 32 ? 32 : T <= 64 ? 64 : T <= 128 ? 128 : 256;
    TORCH_CHECK(T <= 256, "wgemmc: T > 256");
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
    if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 32) wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 64) wgemmc_launch<64, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 128) wgemmc_launch<128, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else wgemmc_launch<256, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""")
# 5. python: custom GEMMs up to 256 tokens; in-kernel routing stays at <= 32 tokens
rep("GEMV_MAX_T = 32\n", "GEMV_MAX_T = 256\nRIK_MAX_T = 32\n")
rep("""    if T <= GEMV_MAX_T:
        # routing happens inside the moe kernel (before its PDL wait); moeprep only normalizes
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0)""",
"""    if T <= RIK_MAX_T:
        # routing happens inside the moe kernel (before its PDL wait); moeprep only normalizes
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0)""")
rep("""                               logits, st["router_bias"], 1, st["mss"])
    else:
        ldp = D_EXPERT + 2 * N_EXPERTS""",
"""                               logits, st["router_bias"], 1, st["mss"])
    elif T <= GEMV_MAX_T:
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1)
        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1,
                               logits, st["router_bias"], 0, st["mss"])
    else:
        ldp = D_EXPERT + 2 * N_EXPERTS""")
for a, b in (('"muse_layer_v46"', '"muse_layer_v47"'), ('"muse_layer_v46_attn"', '"muse_layer_v47_attn"'),
             ('"muse_layer_v46_moe"', '"muse_layer_v47_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
