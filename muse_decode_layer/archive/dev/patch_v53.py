"""sub_v53 = sub_v52 with asynchronous split-K flushes in wgemm / wgemmc: at a row-block change the consumer warpgroups
stage their partial sums in shared memory (bank-padded [col][row]) and continue at once; the side warp adds them to
the output with coalesced red.global.add.v4.f32 (H100 trace, pooler at T=32: a mid-stream flush of 4K scattered
red.adds stalled its CTA 3-7 us while the other CTAs streamed at full bandwidth)."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v52.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v53.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


# helpers
rep("""DEV void red_add(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }""",
    """DEV void red_add(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
DEV void red_add4(float* p, float4 v) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
// Asynchronous split-K flush. Shared layout after the stage ring's barriers: fl_full, fl_empty (mbarriers), the row block
// (int), then the staged partial sums [TN cols][FSTR] floats (FSTR = 132: conflict-free [col][row] stores).
constexpr int FSTR = 132;
template <int TN> constexpr int fl_bytes() { return 32 + TN * FSTR * 4; }
// consumer warpgroups (256 threads): stage d (this thread's rows / cols) and hand the row block to the side warp
template <int TN> DEV void fl_stage(float* d, unsigned char* fl, int rb, int nf, int tid, int wg, int wi, int lane) {
    uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
    int* frb = (int*)(fl + 16);
    float* fb = (float*)(fl + 32);
    mbar_wait(smem_u32(fle), (nf & 1) ^ 1);
    const int rowb = wg * 64 + wi * 16 + (lane >> 2);
    #pragma unroll
    for (int j = 0; j < TN / 8; j++) {
        const int col = j * 8 + (lane & 3) * 2;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            fb[col * FSTR + rowb + h * 8] = d[j * 4 + h * 2];
            fb[(col + 1) * FSTR + rowb + h * 8] = d[j * 4 + h * 2 + 1];
        }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (tid == 0) { *frb = rb; mbar_arrive_cta(smem_u32(flf)); }
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
}
// side warp: add nseg staged row blocks to the output (rows >= N0 go to out1 at (row - N0) % N1)
template <int TN> DEV void fl_drain(unsigned char* fl, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane) {
    uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
    volatile int* frb = (volatile int*)(fl + 16);
    const float* fb = (const float*)(fl + 32);
    for (int f = 0; f < nseg; f++) {
        mbar_wait(smem_u32(flf), f & 1);
        const int rb = *frb;
        float* o; int ld, r0;
        if (rb * 128 < N0) { o = out0; ld = N0; r0 = rb * 128; } else { o = out1; ld = N1; r0 = (rb * 128 - N0) % N1; }
        for (int idx = lane * 4; idx < T * 128; idx += 128) {
            const int col = idx >> 7, row = idx & 127;
            red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive_cta(smem_u32(fle));
    }
}""")

# ---------------- wgemm (SS)
rep("""    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            // weight tiles issued before the dependency wait""", """    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    unsigned char* fl = (unsigned char*)(empty + S);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            // weight tiles issued before the dependency wait""")
rep("""    if (warp == 9) {  // side warp: zero the later kernels' accumulators
        PDL_WAIT();
        for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }""", """    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
        PDL_WAIT();
        for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane);
        return;
    }""")
rep("""    auto flush = [&](int rb) {
        const int row = rb * 128 + wg * 64 + wi * 16 + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < TN / 8; j++) {
            const int col = j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int rr = row + h * 8;
                float* o; int ld, r2;
                if (rr < N0) { o = out0; ld = N0; r2 = rr; } else { o = out1; ld = N1; r2 = (rr - N0) % N1; }
                if (col < T) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);
                if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);
            }
        }
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    };
    int i = 0;
    for (int u = u0; u < u1;) {
        // one row block at a time: the drain + flush sit outside the k loop (no wgmma wait in a divergent branch)""",
    """    int nf = 0;
    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
    int i = 0;
    for (int u = u0; u < u1;) {
        // one row block at a time: the drain + flush sit outside the k loop (no wgmma wait in a divergent branch)""")
rep("""    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + 1024;""", """    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + fl_bytes<TN>() + 1024;""")

# ---------------- wgemmc
rep("""    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            const int nw0 = npre < prew ? npre : prew;""", """    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    unsigned char* fl = (unsigned char*)(empty + S);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            const int nw0 = npre < prew ? npre : prew;""")
rep("""            if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);
    }
    return;
    }""", """            if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);
    }
    if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane);
    return;
    }""")
rep("""    auto flush = [&](int rb) {
        const int row = rb * 128 + wg * 64 + wi * 16 + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < TN / 8; j++) {
            const int col = j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int rr = row + h * 8;
                float* o; int ld, r2;
                if (rr < N0) { o = out0; ld = N0; r2 = rr; } else { o = out1; ld = N1; r2 = (rr - N0) % N1; }
                if (col < T) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);
                if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);
            }
        }
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    };
    uint32_t A0[4][4], A1[4][4];""", """    int nf = 0;
    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
    uint32_t A0[4][4], A1[4][4];""")
rep("""    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + 1024;""", """    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + fl_bytes<TN>() + 1024;""")
for a, b in (('"muse_layer_v52"', '"muse_layer_v53"'), ('"muse_layer_v52_attn"', '"muse_layer_v53_attn"'),
             ('"muse_layer_v52_moe"', '"muse_layer_v53_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
