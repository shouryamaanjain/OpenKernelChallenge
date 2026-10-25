"""Make a per-CTA globaltimer trace build of sub_v82's wgemm_cl: dev/sub_v82_tr.py (+ ext.wgemm_cl_trace())."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    i0 = src.index("DEV void cl_sync() {") if "g_cltr" in src else 0
    head, tail = src[:i0], src[i0:]
    assert tail.count(old) == cnt, (old[:80], tail.count(old))
    src = head + tail.replace(old, new)
rep("""DEV void cl_sync() {""", """__device__ unsigned long long g_cltr[8 * 1024];
DEV unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
DEV void cl_sync() {""")
rep("""    const int KC = K / 64, sp = blockIdx.x, rb = blockIdx.y;
    const int kc0 = KC * sp / SPLIT, nu = KC * (sp + 1) / SPLIT - kc0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }""",
"""    const int KC = K / 64, sp = blockIdx.x, rb = blockIdx.y;
    const int kc0 = KC * sp / SPLIT, nu = KC * (sp + 1) / SPLIT - kc0;
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    if (tid == 0) {
        unsigned smid; asm volatile("mov.u32 %0, %smid;" : "=r"(smid));
        g_cltr[cta * 8 + 0] = gtime(); g_cltr[cta * 8 + 7] = smid;
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }""")
rep("""            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
            const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;
            const uint32_t b0 = smem_u32(smem + slot * STG + ABYTES);""",
"""            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
            if (tid == 0 && i == 0) g_cltr[cta * 8 + 1] = gtime();
            if (tid == 0 && i == nu / 2) g_cltr[cta * 8 + 2] = gtime();
            const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;
            const uint32_t b0 = smem_u32(smem + slot * STG + ABYTES);""")
rep("""        wg_wait<0>();
        // every stage has been consumed: the ring becomes the partial tile [128 rows][RSTR]""",
"""        wg_wait<0>();
        if (tid == 0) g_cltr[cta * 8 + 3] = gtime();
        // every stage has been consumed: the ring becomes the partial tile [128 rows][RSTR]""")
rep("""    cl_sync();   // every CTA's partial tile is in its shared memory
    {""", """    cl_sync();   // every CTA's partial tile is in its shared memory
    if (tid == 0) g_cltr[cta * 8 + 4] = gtime();
    {""")
rep("""    cl_sync();   // no CTA leaves while another still reads its tile
}""", """    if (tid == 0) g_cltr[cta * 8 + 5] = gtime();
    cl_sync();   // no CTA leaves while another still reads its tile
    if (tid == 0) g_cltr[cta * 8 + 6] = gtime();
}
torch::Tensor wgemm_cl_trace() {
    auto t = torch::empty({8 * 1024}, torch::dtype(torch::kInt64));
    cudaMemcpyFromSymbol(t.data_ptr(), g_cltr, sizeof(g_cltr));
    return t;
}""")
rep("""void wgemm_cl(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, int64_t N, int64_t split, int64_t prew);""",
    """void wgemm_cl(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, int64_t N, int64_t split, int64_t prew);
torch::Tensor wgemm_cl_trace();""")
rep('''functions=["wgemmc", "wgemm", "wgemm_cl",''', '''functions=["wgemmc", "wgemm", "wgemm_cl", "wgemm_cl_trace",''')
open(sys.argv[2], "w").write(src)
print("ok")
