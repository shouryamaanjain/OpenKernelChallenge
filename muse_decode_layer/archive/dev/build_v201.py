"""v201 = base + the GEMV producers issue the activation (x) tiles before the post-wait weight tiles (wgemm, wgemmc):
after the PDL wait they used to issue the rest of the prefetch window's weights (npre - nw0 tiles) and only then the x
tiles every first stage needs, so x queued behind up to ~74 KB of weights on the SM's response path (the pooler at
T = 16 / 32: PREW 4 of a 10-stage ring). Now: the stages' arrive.expect_tx first, then all x tiles, then the weights.
python build_v201.py base out tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


# wgemm
rep("""            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }""", """            // x tiles first: they gate the first stages (weights issued after them would sit ahead on the response path)
            for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), ABYTES + TN * 128);
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }
            for (int i = nw0; i < npre; i++)
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, smem_u32(&full[i]));""")
# wgemmc
rep("""            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }""", """            // x tiles first: they gate the first stages (weights issued after them would sit ahead on the response path)
            for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), CT_BYTES + TN * 128);
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }
            for (int i = nw0; i < npre; i++)
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, smem_u32(&full[i]));""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
