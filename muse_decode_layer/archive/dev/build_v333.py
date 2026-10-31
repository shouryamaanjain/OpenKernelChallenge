"""v333 = v331 + UNPZC: the T = 1 z-mode sliced unpooler on 32 clusters x 4 CTAs. Cluster c owns output features
[32c, 32c+32); its rank r takes K [1024r, 1024r+1024) (64 KB of weights = mma B fragments, bulk-loaded before the PDL wait
with the post-norm slice; the expert ids / scales are read before the wait too: moeprep finished before moe8's own wait
released this grid). After the wait the CTA stages only the LOCAL routes' fp32 K slices (each z line is read by 32 CTAs,
not 128: v332's L2 hot spot), 8 warps = 4 feature tiles x 2 K halves of mma.sync m16n8k16 (A = route slots + zero rows),
then a 4-way DSMEM reduction (rank r owns feature tile r) and direct stores of Y [8][N]; the routes' sums of squares are
reduced the same way and stored by cluster 0. Same math as wgemmz's z-mode. Knob _UNPZ (MUSE_UNPZ, default 1).
usage: python dev/build_v333.py   (reads sub_v331.py, writes sub_v333.py)"""
SRC, OUT = "sub_v331.py", "sub_v333.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


KERNEL = r'''
// v333: T = 1 z-mode sliced unpooler on 32 clusters x 4 CTAs (see dev/build_v333.py)
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256, 1) unpzc_kernel(const uint2* __restrict__ w8,
    const float* __restrict__ zr, const int* __restrict__ zids, const int* __restrict__ zls, const float* __restrict__ zgs2,
    const float* __restrict__ zpw, float* __restrict__ Y, float* __restrict__ zss, int N) {
    extern __shared__ __align__(128) unsigned char smem[];   // weights [4 ftiles][64 ktiles][32 lanes] uint2 | pw [1024] | z [8][1024]
    __shared__ __align__(8) uint64_t wbar;
    __shared__ float rx[4][8][8];    // [source rank][route][feature]: this CTA's owned feature tile, from every rank
    __shared__ float rss[4][8];      // [source rank][route]: sums of squares (rank 0 collects)
    __shared__ float red[4][8][8];   // [ftile][route][feature]: K-half 1 partials for the K-half 0 warps
    __shared__ float ssh[2][8];      // [K half][route]
    __shared__ float gsc_s[8];
    __shared__ int locmask;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    uint32_t rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    const int cl = blockIdx.x >> 2;
    constexpr uint32_t WB = 4 * 64 * 32 * 8, PB = 1024 * 4;
    float* pws = reinterpret_cast<float*>(smem + WB);
    float* zs = pws + 1024;
    if (tid == 0) {
        mbar_init(smem_u32(&wbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mbar_expect_tx(smem_u32(&wbar), WB + PB);
        bulk_g2s(smem_u32(smem), w8 + (size_t)blockIdx.x * (WB / 8), WB, smem_u32(&wbar));
        bulk_g2s(smem_u32(pws), zpw + 1024 * rank, PB, smem_u32(&wbar));
    }
    if (tid < 8) {   // the routes' experts: moeprep's output, complete before moe8's own wait released this grid
        const int e = __ldcg(zids + tid) - *zls;
        const bool loc = e >= 0 && e < 32;
        gsc_s[tid] = loc ? __ldg(zgs2 + e) : 0.f;
        const unsigned m = __ballot_sync(0xffu, loc);
        if (tid == 0) locmask = (int)m;
    }
    PDL_WAIT();
    if (tid == 0) PDL_TRIGGER();
    __syncthreads();
    const int lm = locmask;
    #pragma unroll
    for (int c = 0; c < 8; c++) {   // the local routes' K slices (1024 fp32 each: one float4 per thread)
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if ((lm >> c) & 1) v = __ldcg(reinterpret_cast<const float4*>(zr + (size_t)c * 4096 + 1024 * rank) + tid);
        reinterpret_cast<float4*>(zs + c * 1024)[tid] = v;
    }
    __syncthreads();
    mbar_wait(smem_u32(&wbar), 0);
    const int ft = warp & 3, kh = warp >> 2;
    const float gsc = gsc_s[g];
    const float* zrow = zs + g * 1024 + 512 * kh + 2 * t;
    const float* prow = pws + 512 * kh + 2 * t;
    const uint2* Bs = reinterpret_cast<const uint2*>(smem) + (ft * 64 + 32 * kh) * 32 + lane;
    float acc4[4][4] = {};
    float ss = 0.f;
    #pragma unroll
    for (int kt = 0; kt < 32; kt++) {
        float* acc = acc4[kt & 3];
        const float2 z0 = *reinterpret_cast<const float2*>(zrow + 16 * kt), z1 = *reinterpret_cast<const float2*>(zrow + 16 * kt + 8);
        const float2 p0 = *reinterpret_cast<const float2*>(prow + 16 * kt), p1 = *reinterpret_cast<const float2*>(prow + 16 * kt + 8);
        const float v0 = z0.x * gsc * p0.x, v1 = z0.y * gsc * p0.y, v2 = z1.x * gsc * p1.x, v3 = z1.y * gsc * p1.y;
        ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        __nv_bfloat162 a01 = __floats2bfloat162_rn(v0, v1), a45 = __floats2bfloat162_rn(v2, v3);
        const uint4 a = make_uint4(*reinterpret_cast<uint32_t*>(&a01), 0u, *reinterpret_cast<uint32_t*>(&a45), 0u);
        const uint2 b = Bs[kt * 32];
        mma16816(acc, a, b.x, b.y);
    }
    const float y0 = (acc4[0][0] + acc4[1][0]) + (acc4[2][0] + acc4[3][0]);
    const float y1 = (acc4[0][1] + acc4[1][1]) + (acc4[2][1] + acc4[3][1]);
    if (kh == 1) { red[ft][g][2 * t] = y0; red[ft][g][2 * t + 1] = y1; }
    if (ft == 0) {
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (t == 0) ssh[kh][g] = ss;
    }
    __syncthreads();
    if (kh == 0) {   // this CTA's K-slice partial of feature tile ft -> rank ft's rx[rank]
        const float s0 = y0 + red[ft][g][2 * t], s1 = y1 + red[ft][g][2 * t + 1];
        uint32_t ra = smem_u32(&rx[rank][g][2 * t]), rr;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(ra), "r"((uint32_t)ft));
        asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(rr), "f"(s0), "f"(s1) : "memory");
    }
    if (tid < 8) {
        uint32_t ra = smem_u32(&rss[rank][tid]), rr;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(ra), "r"(0u));
        asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rr), "f"(ssh[0][tid] + ssh[1][tid]) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid < 64) {
        const int c = tid >> 3, f = tid & 7;
        Y[(size_t)c * N + 32 * cl + 8 * rank + f] = (rx[0][c][f] + rx[1][c][f]) + (rx[2][c][f] + rx[3][c][f]);
    } else if (cl == 0 && rank == 0 && tid < 72) {
        const int c = tid - 64;
        zss[c] = (rss[0][c] + rss[1][c]) + (rss[2][c] + rss[3][c]);
    }
}

void unpz(torch::Tensor w8, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
          torch::Tensor Y, torch::Tensor ss) {
    const int N = (int)Y.size(1);
    TORCH_CHECK(ids.numel() == 8 && Y.size(0) >= 8 && N % 32 == 0 && w8.numel() == (int64_t)N * 4096 && z.numel() >= 8 * 4096,
                "unpz: one token, 8 route slots, K 4096");
    const size_t smem = 4 * 64 * 32 * 8 + 1024 * 4 + 8 * 1024 * 4;
    static bool init = false;
    if (!init) { cudaFuncSetAttribute(unpzc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); init = true; }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N / 8); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, unpzc_kernel, (const uint2*)w8.data_ptr(), z.data_ptr<float>(), ids.data_ptr<int>(),
                                       ls.data_ptr<int>(), gs2.data_ptr<float>(), pw.data_ptr<float>(), Y.data_ptr<float>(),
                                       ss.data_ptr<float>(), N);
    TORCH_CHECK(e == cudaSuccess, "unpz launch: ", cudaGetErrorString(e));
}
'''
anchor = "void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,\n"
assert s.count(anchor) == 2
i = s.index(anchor)
s = s[:i] + KERNEL.lstrip("\n") + "\n" + s[i:]
i = s.rindex(anchor)
s = s[:i] + ("void unpz(torch::Tensor w8, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,\n"
             "          torch::Tensor Y, torch::Tensor ss);\n") + s[i:]
rep('"lc_edge", "wgemmz", "bnd4z",', '"lc_edge", "wgemmz", "unpz", "bnd4z",')
rep('''        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),''',
    '''        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),
        "unp8": _pack_unpzc(weights["unpooler"][:1024].contiguous()),   # v333: unpzc B fragments''')
rep('''        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW)''',
    '''        if _UNPZ:   # v333: 32 clusters x 4, no split-K red.adds
            ext.unpz(st["unp8"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"])
        else:
            ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW)''')
rep('_UCZ = int(os.environ.get("MUSE_UCZ", "1"))', '_UCZ = int(os.environ.get("MUSE_UCZ", "1"))\n_UNPZ = int(os.environ.get("MUSE_UNPZ", "1"))   # v333: T = 1 z-mode unpooler on 4-CTA clusters')
rep("\n\ndef prepare(weights):\n", '''

def _pack_unpzc(w):
    """[N, 4096] bf16 -> [N / 32 clusters][4 ranks (K quarters)][4 feature tiles][64 k-tiles][32 lanes][4] bf16: lane 4 g + t of
    tile ft holds W[32 c + 8 ft + g][1024 r + 16 kt + 8 h + 2 t + e] (h, e in {0, 1}) = its mma.sync m16n8k16 B fragment.
    A lossless permutation."""
    N, K = w.shape
    return (w.view(N // 32, 4, 8, 4, 64, 2, 4, 2)          # [c][ft][g][r][kt][h][t][e]
            .permute(0, 3, 1, 4, 2, 6, 5, 7).contiguous().view(-1))   # [c][r][ft][kt][g][t][h][e]


def prepare(weights):
''')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
