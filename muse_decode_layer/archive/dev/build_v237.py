"""v237 = v236 + XLD in wgemmc (12-bit pooler + router GEMV at T <= 32, and its other users): the activation tiles of
the units prefetched before the PDL wait are loaded by the 256 consumer threads with plain loads in one round trip
(128B-swizzled, rows >= T zeroed) instead of one 2D TMA per unit. Kernel flag: bit 20 of prew (host: bit 40 of the
int64 argument, knob _XLD). usage: build_v237.py sub_v236.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]


def sub1(text, old, new, cnt=1):
    assert text.count(old) == cnt, (old[:100], text.count(old))
    return text.replace(old, new)


k0 = a.index('wgemmc_kernel(const __grid_constant__')
k1 = a.index('static void wgemmc_launch', k0)
w = a[k0:k1]
w = sub1(w, "    const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);",
         "    const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);\n"
         "    const bool xld = ((prew >> 20) & 1) && pcap == 0;   // v237: pre-wait units' x tiles by plain loads")
w = sub1(w, """                } else {
                    const uint32_t fb = smem_u32(&full[i]);
                    mbar_expect_tx(fb, CT_BYTES + TN * 128);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
                }""", """                } else {
                    const uint32_t fb = smem_u32(&full[i]);
                    mbar_expect_tx(fb, xld ? CT_BYTES : CT_BYTES + TN * 128);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
                }""")
w = sub1(w, """            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }""", """            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, xld ? CT_BYTES : CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            if (!xld)
                for (int i = 0; i < npre; i++) {
                    const int u = u0 + i, kc = u % KC;
                    tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
                }""")
w = sub1(w, """    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;""", """    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    if (xld) {   // v237: x tiles of units 0 .. npre-1 (16-byte chunks; all loads issued before any store)
        constexpr int CPU_ = TN * 8;
        constexpr int MAXC = (S * CPU_ + 255) / 256;
        uint4 v[MAXC];
        const int nch = npre_ * CPU_;
        #pragma unroll
        for (int q = 0; q < MAXC; q++) {
            const int c = tid + q * 256;
            const int i = c / CPU_, r = (c / 8) % TN, jj = c % 8;
            v[q] = make_uint4(0u, 0u, 0u, 0u);
            if (c < nch && r < T) v[q] = __ldcg(reinterpret_cast<const uint4*>(x + (size_t)r * K + ((u0 + i) % KC) * 64 + jj * 8));
        }
        #pragma unroll
        for (int q = 0; q < MAXC; q++) {
            const int c = tid + q * 256;
            const int i = c / CPU_, r = (c / 8) % TN, jj = c % 8;
            if (c < nch) *reinterpret_cast<uint4*>(smem + i * STG + CT_SLOT + r * 128 + ((jj ^ (r & 7)) << 4)) = v[q];
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync 2, 256;" ::: "memory");
    }""")
a = a[:k0] + w + a[k1:]
# host: bit 40 of the int64 prew -> bit 20 of the kernel's prew
old = """    const int ssel = (int)((prew >> 16) & 3);   // ring depth variant (T <= 8 only): 0 = 10 stages, 1 = 8, 2 = 6"""
a = sub1(a, old, old + "\n    if ((prew >> 40) & 1) prew = (prew & 0xFFFFF) | (1 << 20);   // v237 XLD flag for the kernel")
s = s[:m.end()] + a + s[j:]
for o in ['ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | (_OPCAP << 8) | (_OPS << 16))',
          'ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)',
          '(_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_PCAP << 8) | ((_PSS if T <= 8 else 0) << 16))']:
    s = sub1(s, o, o[:-1] + " | (_XLDC << 40))")
s = sub1(s, "_XLD = 1   # v236:", "_XLDC = 1   # v237: the same in wgemmc (pooler + router)\n_XLD = 1   # v236:")
assert s.count('"muse_layer_v236"') == 1
s = s.replace('"muse_layer_v236"', '"muse_layer_v237"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
