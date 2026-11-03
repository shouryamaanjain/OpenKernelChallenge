"""v421 XFIRST: after their PDL wait, wgemmc (pooler, qkv / o-proj 12-bit) and wgemm (o-proj, unpooler) issued the
post-wait weight stages first and the activation (x) tiles last, so the first unit's x tile sat behind up to
(npre - nw0) weight stages in the SM's response FIFO (~80 KB = ~2.3 us at T 16 / 32, where only _PREW = 4 of the S = 10
stages go out pre-wait). With prew bit 22 (wgemmc) / bit 23 (wgemm; _ODELAY narrowed to 7 bits) the x tiles go out
first (after the stages' arrive.expect_tx), then the weights. Knobs _XFIRST_C / _XFIRST_W (call-site bits).
usage: python dev/build_v421.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, cnt, old[:120])
    s = s.replace(old, new)


# wgemmc
rep("""PDL_WAIT();
PDL_TRIGGER();
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
for (int i = nw0; i < npre; i++) {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, CT_BYTES + TN * 128);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, fb);
}
for (int i = 0; i < npre; i++) {
const int u = unit(i), kc = u % KC;
tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
}""", """PDL_WAIT();
PDL_TRIGGER();
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 22) & 1) {   // v421 XFIRST: the x tiles ahead of the post-wait weight stages (SM response FIFO)
for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), CT_BYTES + TN * 128);
for (int i = 0; i < npre; i++) {
const int u = unit(i), kc = u % KC;
tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
for (int i = nw0; i < npre; i++) bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, smem_u32(&full[i]));
} else {
for (int i = nw0; i < npre; i++) {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, CT_BYTES + TN * 128);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, fb);
}
for (int i = 0; i < npre; i++) {
const int u = unit(i), kc = u % KC;
tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
}""")
# wgemm
rep("""PDL_WAIT();
PDL_TRIGGER();
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
for (int i = nw0; i < npre; i++) {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + TN * 128);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
}
for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}""", """PDL_WAIT();
PDL_TRIGGER();
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 23) & 1) {   // v421 XFIRST
for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), ABYTES + TN * 128);
for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
for (int i = nw0; i < npre; i++) bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, smem_u32(&full[i]));
} else {
for (int i = nw0; i < npre; i++) {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + TN * 128);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
}
for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
}""")
rep("if ((prew >> 16) & 0xff) __nanosleep(((prew >> 16) & 0xff) * 1000);", "if ((prew >> 16) & 0x7f) __nanosleep(((prew >> 16) & 0x7f) * 1000);")
# python call sites: pooler (wgemmc pr_c), o-proj (wgemm o_t), unpooler at T <= 8 (wgemm unpooler_t)
rep('''_PREW_E = int(os.environ.get("MUSE_PREW_E", "8"))''', '''_PREW_E = int(os.environ.get("MUSE_PREW_E", "8"))
_XFIRST_C = int(os.environ.get("MUSE_XFIRST_C", "1"))   # v421: wgemmc x tiles before its post-wait weight stages
_XFIRST_W = int(os.environ.get("MUSE_XFIRST_W", "1"))   # v421: wgemm likewise''')
rep('''                   | ((_WCMS if T > 8 else 0) << 20), rfl[:1] if ert else st["nozi"])''',
    '''                   | ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22), rfl[:1] if ert else st["nozi"])''')
rep('''            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))''',
    '''            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24) | (_XFIRST_W << 23))''')
rep('''        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)''',
    '''        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW | (_XFIRST_W << 23))''')
open(dst_f, "w").write(s)
print(dst_f, len(s.encode()))
