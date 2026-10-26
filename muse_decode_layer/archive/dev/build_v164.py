"""v164 = v163 + paced o-proj prefetch: the wgemm producer's pre-wait weight tiles go out with at most _OPCAP in flight
(stage i - cap must have landed: separate "weights landed" barriers wfull[] for the prefetched stages; their full[]
barriers then expect only the activation tile). A burst of 116-132 x 6 x 16 KB queued ahead of the attention's
dependent loads (page table -> KV gathers) delayed them ~3 us; paced, the queue stays short and the prefetch volume is
the same. prew bits: 0-7 count, 8-15 cap, 16-23 delay us, 24-31 grid. Knob _OPCAP (0: off).
python build_v164.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v163.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v164.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v164"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


def krep(old, new):   # within wgemm_kernel's body only (wgemmc_kernel has the same blocks)
    global s
    i = s.index("wgemm_kernel(const __grid_constant__ CUtensorMap xmap")
    j = s.index("static void make_map_rows(", i)
    body = s[i:j]
    assert body.count(old) == 1, (body.count(old), old[:160])
    s = s[:i] + body.replace(old, new) + s[j:]


# kernel: barriers (full, empty, wfull), producer pacing, consumer wait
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
            // weight tiles issued before the dependency wait: at most prew (low 16 bits; a glue kernel before this
            // one is latency-bound; a big prefetch burst delays its memory traffic), after prew >> 16 us
            if ((prew >> 16) & 0xff) __nanosleep(((prew >> 16) & 0xff) * 1000);
            const int nw0 = npre < (prew & 0xffff) ? npre : (prew & 0xffff);
            for (int i = 0; i < nw0; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            PDL_WAIT();
            PDL_TRIGGER();''',
'''            const int npre = npre_;
            // weight tiles issued before the dependency wait: at most prew (low 8 bits; a glue kernel before this
            // one is latency-bound; a big prefetch burst delays its memory traffic), after prew >> 16 us; with a cap
            // (bits 8-15) at most that many in flight (each later tile waits for an earlier one to land)
            if ((prew >> 16) & 0xff) __nanosleep(((prew >> 16) & 0xff) * 1000);
            const int nw0 = nw0_;
            for (int i = 0; i < nw0; i++) {
                if (pcap) {
                    if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
                    const uint32_t wb = smem_u32(&wfull[i]);
                    mbar_expect_tx(wb, ABYTES);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, wb);
                } else {
                    const uint32_t fb = smem_u32(&full[i]);
                    mbar_expect_tx(fb, ABYTES + TN * 128);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
                }
            }
            PDL_WAIT();
            PDL_TRIGGER();
            if (pcap)
                for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);   // the activation tile only''')
krep('''        for (; u < seg_end; ++u, ++i) {
            const int slot = i % S;
            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
            const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;''',
'''        for (; u < seg_end; ++u, ++i) {
            const int slot = i % S;
            if (pcap && i < nw0_) mbar_wait(smem_u32(&wfull[i]), 0);   // paced prefetch: the weight tile itself
            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
            const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;''')
rep('''    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemm_kernel<TN, S>;''', '''    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemm_kernel<TN, S>;''')
# python: knob into the o-proj prew word
rep("\n_ODELAY_MAXT = 8", "\n_OPCAP = int(os.environ.get(\"MUSE_OPCAP\", \"0\"))   # o-proj pre-wait prefetch: at most this many tiles in flight (0: all at once)\n_ODELAY_MAXT = 8")
n = s.count("(10 if og_ else _OPREW) | ((_ODELAY << 16)")
assert n == 2, n
s = s.replace("(10 if og_ else _OPREW) | ((_ODELAY << 16)", "(10 if og_ else _OPREW) | (_OPCAP << 8) | ((_ODELAY << 16)")
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
