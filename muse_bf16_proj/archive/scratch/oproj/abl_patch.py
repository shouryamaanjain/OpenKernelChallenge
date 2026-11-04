# ablation bits for the wgemm (o-proj) harness copy (timing only, wrong results):
#  cdr 16: consumers skip the wgmma; cdr 32: x TMAs issued pre-wait with the W; cdr 64: no flush (no staging, no drain)
def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:120])
    return t.replace(a, b)
def patch(src):
    k0 = src.index("template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__")
    K = src[k0:]
    K = rep1(K, """for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));""",
             """for (int k = 0; k < 4; k++) if (!(cdr & 16)) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));""")
    K = rep1(K, "if (nu > 0) fl_drain<TN>(fl,", "if (nu > 0 && !(cdr & 64)) fl_drain<TN>(fl,")
    K = rep1(K, "if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(", "if (cdr & 64) {} else if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(")
    # x pre-wait: in the pre-wait W loop (non-pcap branch) also issue the x TMA; skip the post-wait x TMAs
    K = rep1(K, """const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + TN * 128);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
}
}
PDL_WAIT();""", """const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + TN * 128);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
if (cdr & 32) tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, ((u0 + i) % KC) * 64, 0, fb);
}
}
PDL_WAIT();""")
    K = rep1(K, """for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
for (int i = nw0; i < npre; i++) bulk_g2s(""", """for (int i = ((cdr & 32) ? nw0 : 0); i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
for (int i = nw0; i < npre; i++) bulk_g2s(""")
    return src[:k0] + K
