"""v305 = v304 + WDB: double-buffered split-K flush staging in wgemmc (prew bit 23, knob _WDB default 1). The consumers
stage flush k in buffer k & 1 (its own full / empty mbarrier pair, parity (k >> 1) & 1) and the side warp drains in the
same order, so a consumer flush never waits for the side warp's drain of the previous segment (with escapes or a slow
drain in between). Shared memory: one more fl_bytes<TN>() (16.9 KB at TN 32). wgemm (bf16 tiles) unchanged.
usage: python dev/build_v305.py   (reads sub_v304.py, writes sub_v305.py)"""
SRC, OUT = "sub_v304.py", "sub_v305.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep("""template <int TN> DEV void fl_stage(float* d, unsigned char* fl, int rb, int nf, int tid, int wg, int wi, int lane) {
    uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
    int* frb = (int*)(fl + 16);
    float* fb = (float*)(fl + 32);
    mbar_wait(smem_u32(fle), (nf & 1) ^ 1);""",
    """template <int TN> DEV void fl_stage(float* d, unsigned char* fl, int rb, int nf, int tid, int wg, int wi, int lane, bool db = false) {
    unsigned char* flx = db ? fl + (nf & 1) * fl_bytes<TN>() : fl;   // v305: double-buffered staging
    const int use = db ? (nf >> 1) : nf;
    uint64_t* flf = (uint64_t*)flx; uint64_t* fle = flf + 1;
    int* frb = (int*)(flx + 16);
    float* fb = (float*)(flx + 32);
    mbar_wait(smem_u32(fle), (use & 1) ^ 1);""")
rep("""template <int TN> DEV void fl_drain(unsigned char* fl, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane,
                                    unsigned long long cmask = ~0ull, int f0 = 0) {
    uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
    volatile int* frb = (volatile int*)(fl + 16);
    const float* fb = (const float*)(fl + 32);
    for (int f = 0; f < nseg; f++) {
        mbar_wait(smem_u32(flf), (f + f0) & 1);""",
    """template <int TN> DEV void fl_drain(unsigned char* fl, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane,
                                    unsigned long long cmask = ~0ull, int f0 = 0, bool db = false) {
    for (int f = 0; f < nseg; f++) {
        const int g = f + f0;
        unsigned char* flx = db ? fl + (g & 1) * fl_bytes<TN>() : fl;   // v305: double-buffered staging
        uint64_t* flf = (uint64_t*)flx; uint64_t* fle = flf + 1;
        volatile int* frb = (volatile int*)(flx + 16);
        const float* fb = (const float*)(flx + 32);
        mbar_wait(smem_u32(flf), (db ? (g >> 1) : g) & 1);""")

# wgemmc kernel: flag, barrier init, flush lambda, drains
k0 = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
k1 = s.index("static void wgemmc_launch(", k0)
body = s[k0:k1]


def brep(old, new, cnt=1):
    global body
    n = body.count(old)
    assert n == cnt, (old[:90], n)
    body = body.replace(old, new)


brep("""    const int pdec = (prew >> 15) & 1;""", """    const int pdec = (prew >> 15) & 1;
    const bool db_ = (prew >> 23) & 1;     // v305: double-buffered flush staging""")
brep("""        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);""",
     """        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
        mbar_init(smem_u32(fl + fl_bytes<TN>()), 1); mbar_init(smem_u32(fl + fl_bytes<TN>() + 8), 1);""")
brep("""    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };""",
     """    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane, db_); };""")
brep("""(n1 > 0) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);""",
     """(n1 > 0) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane, ~0ull, 0, db_);""")
brep("""(n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);""",
     """(n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1, db_);""")
s = s[:k0] + body + s[k1:]
# launcher: room for the second buffer
rep("""    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemmc_kernel<TN, S, MS>;""",
    """    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + 2 * fl_bytes<TN>() + 1024;   // v305: two staging buffers
    auto k = wgemmc_kernel<TN, S, MS>;""")
# knob + call sites
rep('_WEF = int(os.environ.get("MUSE_WEF", "1"))   # v304: wgemmc escapes first (prew bit 22)',
    '_WEF = int(os.environ.get("MUSE_WEF", "1"))   # v304: wgemmc escapes first (prew bit 22)\n'
    '_WDB = int(os.environ.get("MUSE_WDB", "1"))   # v305: wgemmc double-buffered flush staging (prew bit 23)')
rep("(_WEF << 22)", "(_WEF << 22) | (_WDB << 23)", 4)
rep('load_inline("muse_layer_v304"', 'load_inline("muse_layer_v305"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
