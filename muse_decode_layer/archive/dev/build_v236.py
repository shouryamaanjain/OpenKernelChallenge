"""v236 = v232 + XLD in wgemm (o-proj at T <= 32, T <= 8 unpooler on wgemm): the activation tiles of the units whose weights
were prefetched before the PDL wait are loaded by the 256 consumer threads with plain loads in ONE round trip (written in
the 128B-swizzled layout the x TMA produces, rows >= T zeroed, fence.proxy.async + a consumer named barrier) instead of
one 2D TMA per unit: local per-unit stamps (d1 s o-proj, all tiles pre-wait) showed those TMAs completing 0.32 us apart,
serially (9 units -> ~2.9 us). Units beyond the pre-wait ring keep the weight + x TMA. Knob _XLD (prew bit 40; 0 = old).
usage: build_v236.py sub_v232.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]


def sub1(text, old, new, cnt=1):
    assert text.count(old) == cnt, (old[:100], text.count(old))
    return text.replace(old, new)


k0 = a.index('wgemm_kernel(const __grid_constant__ CUtensorMap xmap')
k1 = a.index('static void make_map_rows', k0)
w = a[k0:k1]
# kernel parameters: x base pointer (row stride K) for XLD (nullptr: TMA path)
w = sub1(w, "const float* __restrict__ zgs2, const float* __restrict__ zpw, float* __restrict__ zss) {",
         "const float* __restrict__ zgs2, const float* __restrict__ zpw, float* __restrict__ zss,\n"
         "             const __nv_bfloat16* __restrict__ xg) {")
w = sub1(w, "    constexpr bool zm = ZM;   // z-mode at compile time: the normal instantiations keep their registers",
         "    constexpr bool zm = ZM;   // z-mode at compile time: the normal instantiations keep their registers\n"
         "    const bool xld = !zm && xg != nullptr && pcap == 0;   // v236: pre-wait units' x tiles by plain loads")
# producer: pre-wait weight tiles expect only the weights under XLD; no x TMA for i < npre
w = sub1(w, """                } else {
                    const uint32_t fb = smem_u32(&full[i]);
                    mbar_expect_tx(fb, ABYTES + TN * 128);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
                }""", """                } else {
                    const uint32_t fb = smem_u32(&full[i]);
                    mbar_expect_tx(fb, xld ? ABYTES : ABYTES + TN * 128);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
                }""")
w = sub1(w, """            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }""", """            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, xld ? ABYTES : ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            if (!xld)
                for (int i = 0; i < npre; i++) {
                    const int u = u0 + i, kc = u % KC;
                    tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
                }""")
# consumers: after the wait, the npre units' x tiles in one round trip
w = sub1(w, """    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;""", """    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    if (xld) {   // v236: x tiles of units 0 .. npre-1 (16-byte chunks; all loads issued before any store)
        constexpr int CPU_ = TN * 8;                  // chunks per unit tile (TN rows x 8)
        constexpr int MAXC = (S * CPU_ + 255) / 256;  // per thread
        uint4 v[MAXC];
        const int nch = npre_ * CPU_;
        #pragma unroll
        for (int q = 0; q < MAXC; q++) {
            const int c = tid + q * 256;
            const int i = c / CPU_, r = (c / 8) % TN, jj = c % 8;
            v[q] = make_uint4(0u, 0u, 0u, 0u);
            if (c < nch && r < T) v[q] = __ldcg(reinterpret_cast<const uint4*>(xg + (size_t)r * K + ((u0 + i) % KC) * 64 + jj * 8));
        }
        #pragma unroll
        for (int q = 0; q < MAXC; q++) {
            const int c = tid + q * 256;
            const int i = c / CPU_, r = (c / 8) % TN, jj = c % 8;
            if (c < nch) *reinterpret_cast<uint4*>(smem + i * STG + ABYTES + r * 128 + ((jj ^ (r & 7)) << 4)) = v[q];
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync 2, 256;" ::: "memory");
    }""")
a = a[:k0] + w + a[k1:]
# launcher: pass x (or nullptr)
old = """                         const int* zls = nullptr, const float* zgs2 = nullptr, const float* zpw = nullptr, float* zss = nullptr) {"""
a = sub1(a, old, """                         const int* zls = nullptr, const float* zgs2 = nullptr, const float* zpw = nullptr, float* zss = nullptr,
                         const __nv_bfloat16* xg = nullptr) {""")
a = sub1(a, """               wm_base, wm_U, wm_G, wm_skip, wm_n, zr, zids, zls, zgs2, zpw, zss);""",
         """               wm_base, wm_U, wm_G, wm_skip, wm_n, zr, zids, zls, zgs2, zpw, zss, xg);""")
# wgemm(): XLD when prew bit 40 is set
blk_old = """    const int grid = (int)((prew >> 24) & 0xff);   // 0: all 132 SMs; else that many CTAs with 10 stages (T <= 8)
    if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);"""
Z = "0, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, xg"
blk_new = """    const int grid = (int)((prew >> 24) & 0xff);   // 0: all 132 SMs; else that many CTAs with 10 stages (T <= 8)
    const __nv_bfloat16* xg = ((prew >> 40) & 1) ? (const __nv_bfloat16*)x.data_ptr() : nullptr;   // v236 XLD
    if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, xg);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, xg);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, xg);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, xg);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, xg);"""
k = a.index("void wgemm(torch::Tensor wpk")
kk = a.index(blk_old, k)
assert kk < a.index("void wgemmw(", k)
a = a[:kk] + blk_new + a[kk + len(blk_old):]
s = s[:m.end()] + a + s[j:]
# python: knob into bit 40 of the wgemm prew arguments (o-proj; T <= 8 unpooler when not z-mode)
s = sub1(s, "_OPC = int(os.environ.get(\"MUSE_OPC\", \"0\"))",
         "_XLD = 1   # v236: wgemm loads the pre-wait units' activation tiles by plain loads (one round trip) instead of per-unit TMAs\n"
         "_OPC = int(os.environ.get(\"MUSE_OPC\", \"0\"))")
for o in ['ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | (_OPCAP << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))',
          'ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)']:
    s = sub1(s, o, o[:-1] + " | (_XLD << 40))")
assert s.count('"muse_layer_v232"') == 1
s = s.replace('"muse_layer_v232"', '"muse_layer_v236"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
