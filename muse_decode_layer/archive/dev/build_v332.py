"""v332 = v331 + UNPZ: the T = 1 z-mode sliced unpooler without split-K. 128 CTAs x 8 output features over the full K = 4096
(B operand = the weights, 8 features x 16 k per mma.sync m16n8k16; A = the 8 route slots + 8 zero rows), the CTA's 64 KB
of weights and the post-norm vector bulk-loaded before the PDL wait, the local routes' fp32 rows read once per lane after
it, 8 warps over K and a shared-memory reduction, direct stores of Y [8][N] (no red.add drain before the boundary) and of
the routes' sums of squares (CTA 0). Same math as wgemmz's z-mode (v = (z * g) * pw, bf16 into the mma, fp32 sums of
squares before rounding). Knob _UNPZ (MUSE_UNPZ, default 1).
usage: python dev/build_v332.py   (reads sub_v331.py, writes sub_v332.py)"""
SRC, OUT = "sub_v331.py", "sub_v332.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


KERNEL = r'''
// v332: T = 1 z-mode sliced unpooler without split-K (see dev/build_v332.py)
__global__ void __launch_bounds__(256, 1) unpz_kernel(const uint2* __restrict__ w8, const float* __restrict__ zr,
    const int* __restrict__ zids, const int* __restrict__ zls, const float* __restrict__ zgs2, const float* __restrict__ zpw,
    float* __restrict__ Y, float* __restrict__ zss, int N) {
    extern __shared__ __align__(128) unsigned char smem[];   // [256 k-tiles][32 lanes] uint2 weights, then pw [4096]
    __shared__ __align__(8) uint64_t wbar;
    __shared__ float red[8][8][8];   // [warp][route][feature]
    __shared__ float ssw[8][8];      // [warp][route]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int j = blockIdx.x;
    constexpr uint32_t WB = 256 * 32 * 8, PB = 4096 * 4;
    if (tid == 0) {
        mbar_init(smem_u32(&wbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mbar_expect_tx(smem_u32(&wbar), WB + PB);
        bulk_g2s(smem_u32(smem), w8 + (size_t)j * (WB / 8), WB / 2, smem_u32(&wbar));
        bulk_g2s(smem_u32(smem + WB / 2), w8 + (size_t)j * (WB / 8) + WB / 16, WB / 2, smem_u32(&wbar));
        bulk_g2s(smem_u32(smem + WB), zpw, PB, smem_u32(&wbar));
    }
    PDL_WAIT();
    if (tid == 0) PDL_TRIGGER();
    const int kb = warp * 512 + 2 * t;
    const float* zrow = zr + (size_t)g * 4096 + kb;
    float2 za[32], zb[32];
    #pragma unroll
    for (int kt = 0; kt < 32; kt++) {   // every slot's row (non-local rows are zero): no wait on the ids round trip
        za[kt] = __ldcg(reinterpret_cast<const float2*>(zrow + 16 * kt));
        zb[kt] = __ldcg(reinterpret_cast<const float2*>(zrow + 16 * kt + 8));
    }
    const int ls = *zls;
    const int e = __ldcg(zids + g) - ls;
    const bool loc = e >= 0 && e < 32;
    const float gsc = loc ? __ldg(zgs2 + e) : 0.f;
    __syncthreads();   // wbar's init is visible to every thread before anyone waits on it
    mbar_wait(smem_u32(&wbar), 0);
    const float* pws = reinterpret_cast<const float*>(smem + WB) + kb;
    const uint2* Bs = reinterpret_cast<const uint2*>(smem) + (warp * 32) * 32 + lane;
    float acc4[4][4] = {};
    float ss = 0.f;
    #pragma unroll
    for (int kt = 0; kt < 32; kt++) {
        float* acc = acc4[kt & 3];   // four independent mma chains
        const float2 p0 = *reinterpret_cast<const float2*>(pws + 16 * kt);
        const float2 p1 = *reinterpret_cast<const float2*>(pws + 16 * kt + 8);
        const float v0 = za[kt].x * gsc * p0.x, v1 = za[kt].y * gsc * p0.y;
        const float v2 = zb[kt].x * gsc * p1.x, v3 = zb[kt].y * gsc * p1.y;
        ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        __nv_bfloat162 a01 = __floats2bfloat162_rn(v0, v1), a45 = __floats2bfloat162_rn(v2, v3);
        const uint4 a = make_uint4(*reinterpret_cast<uint32_t*>(&a01), 0u, *reinterpret_cast<uint32_t*>(&a45), 0u);
        const uint2 b = Bs[kt * 32];
        mma16816(acc, a, b.x, b.y);
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    if (t == 0) ssw[warp][g] = ss;
    red[warp][g][2 * t] = (acc4[0][0] + acc4[1][0]) + (acc4[2][0] + acc4[3][0]);
    red[warp][g][2 * t + 1] = (acc4[0][1] + acc4[1][1]) + (acc4[2][1] + acc4[3][1]);
    __syncthreads();
    if (tid < 64) {
        const int r = tid >> 3, f = tid & 7;
        float y = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; w++) y += red[w][r][f];
        Y[(size_t)r * N + 8 * j + f] = y;
    } else if (j == 0 && tid < 72) {
        const int r = tid - 64;
        float q = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; w++) q += ssw[w][r];
        zss[r] = q;
    }
}

void unpz(torch::Tensor w8, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
          torch::Tensor Y, torch::Tensor ss) {
    const int N = (int)Y.size(1);
    TORCH_CHECK(ids.numel() == 8 && Y.size(0) >= 8 && N % 8 == 0 && w8.numel() == (int64_t)N * 4096 && z.numel() >= 8 * 4096,
                "unpz: one token, 8 route slots, K 4096");
    const size_t smem = 256 * 32 * 8 + 4096 * 4;
    static bool init = false;
    if (!init) { cudaFuncSetAttribute(unpz_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); init = true; }
    launch_pdl(unpz_kernel, dim3(N / 8), dim3(256), smem, at::cuda::getCurrentCUDAStream(),
               (const uint2*)w8.data_ptr(), z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
               gs2.data_ptr<float>(), pw.data_ptr<float>(), Y.data_ptr<float>(), ss.data_ptr<float>(), N);
}
'''
# insert the kernel + host right before the wgemmz host function
anchor = "void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,\n"
assert s.count(anchor) == 2   # definition + declaration
i = s.index(anchor)
s = s[:i] + KERNEL.lstrip("\n") + "\n" + s[i:]
# declaration + binding
i = s.rindex(anchor)   # the declaration in CPP_SRC (the last occurrence)
s = s[:i] + ("void unpz(torch::Tensor w8, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,\n"
             "          torch::Tensor Y, torch::Tensor ss);\n") + s[i:]
rep('"lc_edge", "wgemmz", "bnd4z",', '"lc_edge", "wgemmz", "unpz", "bnd4z",')
# python: the packed weights in prepare (next to unpooler_t) and the call
rep('''        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),''',
    '''        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),
        "unp8": _pack_unpz(weights["unpooler"][:1024].contiguous()),   # v332: unpz B fragments''')
rep('''        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW)''',
    '''        if _UNPZ:   # v332: no split-K
            ext.unpz(st["unp8"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"])
        else:
            ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW)''')
rep('_UCZ = int(os.environ.get("MUSE_UCZ", "1"))', '_UCZ = int(os.environ.get("MUSE_UCZ", "1"))\n_UNPZ = int(os.environ.get("MUSE_UNPZ", "1"))   # v332: T = 1 z-mode unpooler without split-K')
rep("\n\ndef prepare(weights):\n", '''

def _pack_unpz(w):
    """[N, 4096] bf16 -> [N / 8][256 k-tiles][32 lanes][4] bf16: lane 4 g + t holds W[8 j + g][16 kt + 8 h + 2 t + e] (h, e in
    {0, 1}) = its mma.sync m16n8k16 B fragment (k 2t, 2t+1 | 2t+8, 2t+9; n g). A lossless permutation."""
    N, K = w.shape
    return w.view(N // 8, 8, K // 16, 2, 4, 2).permute(0, 2, 1, 4, 3, 5).contiguous().view(-1)


def prepare(weights):
''')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
