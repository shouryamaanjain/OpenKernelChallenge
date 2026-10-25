"""sub_v81 = sub_v75 + wgemm_cl: for 32 < T <= 128 the o-proj and unpooler run on a split-K GEMM where each 128-row block
is one thread-block cluster of SPLIT CTAs (disjoint K ranges): partial tiles are reduce-scattered through DSMEM and the
outputs written with plain stores (no red.add flush tail, no zeroing); weights prefetched before the PDL wait."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v75.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v81.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


def ss_struct(n):
    nd = n // 2
    outs = ", ".join(f"%{i}" for i in range(nd))
    cons = ", ".join(f"R4({i})" for i in range(0, nd, 4))
    return (f"template <> struct WGS<{n}> {{\n    static DEV void mma(float* d, uint64_t a, uint64_t b) {{\n"
            f"        asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n\"\n"
            f"            \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, %{nd}, %{nd + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n"
            f"            : {cons} : \"l\"(a), \"l\"(b));\n    }}\n}};\n")


KER = ss_struct(128) + r'''
// ---------------------------------------------------------------------------------------------
// Cluster split-K GEMM (32 < T <= 128): out[T, N] = x[T, K] @ W[N, K]^T (fp32 out, plain stores). Grid (SPLIT, N/128),
// cluster (SPLIT, 1, 1): CTA s of a cluster does row block blockIdx.y over k-chunks [KC s / SPLIT, KC (s+1) / SPLIT)
// with the wgemm schedule (tile-major W, TMA token tile, 2 consumer warpgroups x m64nTNk16 SS); then every CTA parks
// its partial 128 x TN tile in shared memory and reduces rows [128 s / SPLIT, 128 (s+1) / SPLIT) of the block over the
// cluster (DSMEM loads) straight into out.
// ---------------------------------------------------------------------------------------------
DEV uint32_t cl_mapa(uint32_t saddr, int rank) {
    uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(saddr), "r"(rank)); return r;
}
DEV float cl_ld(uint32_t addr) { float v; asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v; }
DEV void cl_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
template <int TN, int S, int SPLIT>
__global__ void __launch_bounds__(288, 1)
wgemm_cl_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out,
                int T, int N, int K, int prew) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int ABYTES = 128 * 128;
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = ABYTES + BBYTES;
    constexpr int RSTR = TN + 1;   // partial-tile row stride (floats): conflict-free column reads
    static_assert(128 * RSTR * 4 <= S * STG, "partial tile fits in the ring");
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, sp = blockIdx.x, rb = blockIdx.y;
    const int kc0 = KC * sp / SPLIT, nu = KC * (sp + 1) / SPLIT - kc0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            const int nw0 = npre < prew ? npre : prew;
            for (int i = 0; i < nw0; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + ((size_t)rb * KC + kc0 + i) * ABYTES, ABYTES, fb);
            }
            PDL_WAIT();
            PDL_TRIGGER();
            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + ((size_t)rb * KC + kc0 + i) * ABYTES, ABYTES, fb);
            }
            for (int i = 0; i < npre; i++) tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, (kc0 + i) * 64, 0, smem_u32(&full[i]));
            for (int i = npre; i < nu; i++) {
                const int slot = i % S;
                mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                const uint32_t fb = smem_u32(&full[slot]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + ((size_t)rb * KC + kc0 + i) * ABYTES, ABYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + ABYTES), &xmap, (kc0 + i) * 64, 0, fb);
            }
        }
        __syncwarp();
    } else {
        PDL_WAIT();
        const int wg = warp >> 2, wi = warp & 3;
        float d[TN / 2];
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
        for (int i = 0; i < nu; i++) {
            const int slot = i % S;
            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
            const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;
            const uint32_t b0 = smem_u32(smem + slot * STG + ABYTES);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
            wg_commit();
            wg_wait<1>();
            if (i > 0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
        }
        wg_wait<0>();
        // every stage has been consumed: the ring becomes the partial tile [128 rows][RSTR]
        asm volatile("bar.sync 1, 256;" ::: "memory");
        float* pt = (float*)smem;
        const int row = wg * 64 + wi * 16 + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < TN / 8; j++) {
            const int col = j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                pt[(row + h * 8) * RSTR + col] = d[j * 4 + h * 2];
                pt[(row + h * 8) * RSTR + col + 1] = d[j * 4 + h * 2 + 1];
            }
        }
    }
    cl_sync();   // every CTA's partial tile is in its shared memory
    {
        const int r0 = 128 * sp / SPLIT, nr = 128 * (sp + 1) / SPLIT - r0;
        const uint32_t base = smem_u32(smem);
        uint32_t rbase[SPLIT];
        #pragma unroll
        for (int c = 0; c < SPLIT; c++) rbase[c] = cl_mapa(base, c);
        for (int idx = tid; idx < nr * T; idx += 288) {
            const int t = idx / nr, r = r0 + idx % nr;
            const uint32_t off = (uint32_t)((r * RSTR + t) * 4);
            float v = 0.f;
            #pragma unroll
            for (int c = 0; c < SPLIT; c++) v += cl_ld(rbase[c] + off);
            out[(size_t)t * N + rb * 128 + r] = v;
        }
    }
    cl_sync();   // no CTA leaves while another still reads its tile
}
template <int TN, int S, int SPLIT>
static void wgemm_cl_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o, int T, int N, int K, int prew) {
    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + 1024;
    auto k = wgemm_cl_kernel<TN, S, SPLIT>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(SPLIT, N / 128, 1);
    cfg.blockDim = dim3(288, 1, 1);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = SPLIT; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 2;
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, xm, wpk, o, T, N, K, prew);
    TORCH_CHECK(e == cudaSuccess, "wgemm_cl launch: ", cudaGetErrorString(e));
}
void wgemm_cl(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, int64_t N, int64_t split, int64_t prew) {
    const int T = x.size(0), K = x.size(1);
    TORCH_CHECK(T > 32 && T <= 128 && N % 128 == 0, "wgemm_cl: 32 < T <= 128");
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, 128);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o = out.data_ptr<float>();
    if (split == 2) wgemm_cl_launch<128, 4, 2>(xm, wp, o, T, (int)N, K, (int)prew);
    else wgemm_cl_launch<128, 4, 4>(xm, wp, o, T, (int)N, K, (int)prew);
}
'''
anchor = "static void make_map_rows(CUtensorMap* m, const void* base, int rows, int cols, int box_rows) {"
i = s.index(anchor)
j = s.index("\n}\n", i) + 3
s = s[:j] + KER + s[j:]
rep("""void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route);
void wgemm(""", """void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route);
void wgemm_cl(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, int64_t N, int64_t split, int64_t prew);
void wgemm(""")
rep('''functions=["wgemmc", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc"],''',
    '''functions=["wgemmc", "wgemm", "wgemm_cl", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc"],''')
# kernel_fn: o-proj and unpooler for 32 < T <= 128
rep("""    else:
        a = torch.mm(og, st["o"].t(), out_dtype=torch.float32)""", """    elif T <= 128 and _GCL:
        a = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
        ext.wgemm_cl(st["o_t"], og, a, HIDDEN, 2, 4)
    else:
        a = torch.mm(og, st["o"].t(), out_dtype=torch.float32)""")
rep("""    else:
        f = torch.mm(moe, st["unpooler"].t(), out_dtype=torch.float32)""", """    elif T <= 128 and _GCL:
        f = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
        ext.wgemm_cl(st["unpooler_t"], moe, f, HIDDEN, 2, 4)
    else:
        f = torch.mm(moe, st["unpooler"].t(), out_dtype=torch.float32)""")
rep("_NOZERO = [None]\n", "_NOZERO = [None]\n_GCL = int(os.environ.get(\"MUSE_GCL\", \"1\"))\n", 1)
for a2, b2 in (('"muse_layer_v75"', '"muse_layer_v81"'), ('"muse_layer_v75_attn"', '"muse_layer_v81_attn"'),
               ('"muse_layer_v75_moe"', '"muse_layer_v81_moe"')):
    rep(a2, b2)
open(OUT, "w").write(s)
print("wrote", OUT)
