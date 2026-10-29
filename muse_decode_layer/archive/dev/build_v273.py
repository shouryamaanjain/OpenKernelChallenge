# v273 = v272 + decoupled paced pre-wait prefetch for the o-proj (wgemm) and the pooler (wgemmc).
# The H200 queue probe (dev/mb/qprobe.py, job 5f368ab8): 48 KB/SM in flight already gives 99% of the DRAM bandwidth with
# 0.5 us flags / 0.57 us dependent loads, while the o-proj's pre-wait burst at T <= 8 sliding (all ~9 tiles, ~144 KB/SM
# on 116 CTAs, 16.7 MB) lands right when the attention starts its post-qkv rounds (ltrig 2): each of its loads then
# waits ~3.7 us. The old cap (_OPCAP / _PCAP) made the producer thread wait for landings BEFORE its PDL wait, so it
# reached the wait late. Here (cap field bit 7 = prew bit 15) the side warp (warp 9, idle until its own PDL wait)
# issues the pre-wait tiles with at most cap in flight on their wfull[] barriers, and the producer goes straight to
# the PDL wait (then the activation tiles, as in the paced path). Knobs _OPDEC / _PDEC (0: v272 behaviour).
# usage: python build_v273.py sub_v272.py sub_v273.py
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:160])
    s = s.replace(old, new)


# ---- both kernels: cap field = 7-bit cap + decoupled flag
rep("""    const int pcap = (prew >> 8) & 0xff;   // > 0: at most pcap pre-wait weight tiles in flight""",
    """    const int pcap = (prew >> 8) & 0x7f;   // > 0: at most pcap pre-wait weight tiles in flight
    const int pdec = (prew >> 15) & 1;     // v273: the side warp issues them (the producer goes straight to its wait)""", 2)

# ---- wgemm (o-proj): producer skips the pre-wait loop; side warp issues it paced before its wait
rep("""            if ((prew >> 16) & 0xff) __nanosleep(((prew >> 16) & 0xff) * 1000);
            const int nw0 = nw0_;
            for (int i = 0; i < nw0; i++) {
                if (pcap) {
                    if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
                    const uint32_t wb = smem_u32(&wfull[i]);
                    mbar_expect_tx(wb, ABYTES);""", """            if ((prew >> 16) & 0xff) __nanosleep(((prew >> 16) & 0xff) * 1000);
            const int nw0 = nw0_;
            for (int i = 0; i < (pdec ? 0 : nw0); i++) {
                if (pcap) {
                    if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
                    const uint32_t wb = smem_u32(&wfull[i]);
                    mbar_expect_tx(wb, ABYTES);""")
rep("""    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
        PDL_WAIT();""", """    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
        if (pdec && lane == 0) {   // v273: the paced pre-wait weight tiles (at most pcap in flight)
            for (int i = 0; i < nw0_; i++) {
                if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
                const uint32_t wb = smem_u32(&wfull[i]);
                mbar_expect_tx(wb, ABYTES);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, wb);
            }
        }
        __syncwarp();
        PDL_WAIT();""")

# ---- wgemmc (pooler): same
rep("""            const int npre = npre_;
            const int nw0 = nw0_;
            for (int i = 0; i < nw0; i++) {
                if (pcap) {
                    if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
                    const uint32_t wb = smem_u32(&wfull[i]);
                    mbar_expect_tx(wb, CT_BYTES);""", """            const int npre = npre_;
            const int nw0 = nw0_;
            for (int i = 0; i < (pdec ? 0 : nw0); i++) {
                if (pcap) {
                    if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
                    const uint32_t wb = smem_u32(&wfull[i]);
                    mbar_expect_tx(wb, CT_BYTES);""")
rep("""    const int etot = esc_off[U];
    const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
    PDL_WAIT();""", """    const int etot = esc_off[U];
    const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
    if (pdec && lane == 0) {   // v273: the paced pre-wait weight tiles (at most pcap in flight)
        for (int i = 0; i < nw0_; i++) {
            if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
            const uint32_t wb = smem_u32(&wfull[i]);
            mbar_expect_tx(wb, CT_BYTES);
            bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb);
        }
    }
    __syncwarp();
    PDL_WAIT();""")

# ---- host: knobs
rep("""_OPCAP = int(os.environ.get("MUSE_OPCAP", "0"))   # o-proj pre-wait prefetch: at most this many tiles in flight (0: all at once)""",
    """_OPCAP = int(os.environ.get("MUSE_OPCAP", "0"))   # o-proj pre-wait prefetch: at most this many tiles in flight (0: all at once)
_OPDEC = int(os.environ.get("MUSE_OPDEC", "0"))   # v273: with _OPCAP, the side warp issues the paced tiles (producer waits at once)
_PDEC = int(os.environ.get("MUSE_PDEC", "0"))     # v273: same for the pooler (_PCAP)""")
n_op = s.count("(_OPCAP << 8)")
assert n_op == 3, n_op
s = s.replace("(_OPCAP << 8)", "((_OPCAP | (128 if (_OPDEC and _OPCAP) else 0)) << 8)")
n_p = s.count("(_PCAP << 8)")
assert n_p >= 1, n_p
s = s.replace("(_PCAP << 8)", "((_PCAP | (128 if (_PDEC and _PCAP) else 0)) << 8)")
print("o-proj call sites", n_op, "pooler call sites", n_p)
s = s.replace('"muse_layer_v272"', '"muse_layer_v273"').replace('"muse_layer_v272_attn"', '"muse_layer_v273_attn"')
s = s.replace('"muse_layer_v272_px"', '"muse_layer_v273_px"').replace('"muse_layer_v272_m8"', '"muse_layer_v273_m8"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
