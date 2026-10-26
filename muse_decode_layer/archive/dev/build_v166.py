"""v166 = v165 + paced pooler prefetch (_PCAP): wgemmc's pre-wait weight tiles with at most cap in flight (wfull[]
barriers for the prefetched stages, as v164's wgemm), so the latency-bound boundary before it (bnd4) is not queued behind
a 132 x 4 x 13 KB burst. prew bits: 0-7 count, 8-15 cap. Knob _PCAP (0: off).  python build_v166.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v165.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v166.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v166"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


def krep(old, new):   # within wgemmc_kernel's body only
    global s
    i = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
    j = s.index("static void wgemmc_launch(", i)
    body = s[i:j]
    assert body.count(old) == 1, (body.count(old), old[:160])
    s = s[:i] + body.replace(old, new) + s[j:]


krep('''    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    unsigned char* fl = (unsigned char*)(empty + S);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }''',
'''    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    uint64_t* wfull = empty + S;   // paced prefetch: the pre-wait weight tiles' own completion barriers
    unsigned char* fl = (unsigned char*)(wfull + S);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    const int pcap = (prew >> 8) & 0xff;   // > 0: at most pcap pre-wait weight tiles in flight
    const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); mbar_init(smem_u32(&wfull[i]), 1); }''')
krep('''            const int npre = nu < S ? nu : S;
            const int nw0 = npre < prew ? npre : prew;
            for (int i = 0; i < nw0; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            PDL_WAIT();
            PDL_TRIGGER();''',
'''            const int npre = npre_;
            const int nw0 = nw0_;
            for (int i = 0; i < nw0; i++) {
                if (pcap) {
                    if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
                    const uint32_t wb = smem_u32(&wfull[i]);
                    mbar_expect_tx(wb, CT_BYTES);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, wb);
                } else {
                    const uint32_t fb = smem_u32(&full[i]);
                    mbar_expect_tx(fb, CT_BYTES + TN * 128);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
                }
            }
            PDL_WAIT();
            PDL_TRIGGER();
            if (pcap)
                for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);   // the activation tile only''')
krep('''        const int slot = ii % S;
        mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
        const unsigned char* tp = smem + slot * STG;''',
'''        const int slot = ii % S;
        if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);   // paced prefetch: the weight tile itself
        mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
        const unsigned char* tp = smem + slot * STG;''')
# host smem: one more barrier array (wgemmc_launch)
i = s.index("static void wgemmc_launch(")
j = s.index("\n}", i)
blk = s[i:j]
assert blk.count("2 * S * 8") == 1, blk.count("2 * S * 8")
s = s[:i] + blk.replace("2 * S * 8", "3 * S * 8") + s[j:]
rep('''        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)''',
    '''        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW | (_PCAP << 8))''')
rep("\n_OPCAP = ", "\n_PCAP = int(os.environ.get(\"MUSE_PCAP\", \"0\"))   # pooler pre-wait prefetch: at most this many tiles in flight (0: all at once)\n_OPCAP = ")
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
