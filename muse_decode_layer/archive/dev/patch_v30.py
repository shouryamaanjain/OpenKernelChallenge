"""sub_v30 = sub_v29 + compressed-weight wgemm (wgemmc) for the T <= 32 dense projections: 12-bit lossless tiles."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v29.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v30.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


s = s.replace('"muse_layer_v29"', '"muse_layer_v30"').replace('"muse_layer_v29_attn"', '"muse_layer_v30_attn"').replace('"muse_layer_v29_moe"', '"muse_layer_v30_moe"')

CU = r'''
// ---------------------------------------------------------------------------------------------
// Compressed-weight wgemm (wgemmc): the wgemm schedule with 12-bit lossless weight tiles (see _ct_compress): per
// value the low byte (exponent LSB + mantissa) verbatim and a 4-bit code (sign | exp[7:1] - base, per-tile base),
// laid out as each consumer lane's wgmma A fragments; up to 16 exact high-byte patches per tile for values outside
// the window. Consumers decode a tile into registers (12 ALU ops per 8 values) and issue wgmma RS.
// ---------------------------------------------------------------------------------------------
constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312;
DEV void wgmma_n24(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <int TN> DEV void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t desc) {
    if constexpr (TN == 8) wgmma_n8(d, a[0], a[1], a[2], a[3], desc);
    else if constexpr (TN == 16) wgmma_n16(d, a[0], a[1], a[2], a[3], desc);
    else if constexpr (TN == 24) wgmma_n24(d, a[0], a[1], a[2], a[3], desc);
    else wgmma_n32(d, a[0], a[1], a[2], a[3], desc);
}
DEV uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
DEV void ct_decode(const unsigned char* tile, int w, int lane, uint32_t (&A)[4][4]) {
    const uint4 c0 = *(const uint4*)(tile + (w * 3 + 0) * 512 + lane * 16);
    const uint4 c1 = *(const uint4*)(tile + (w * 3 + 1) * 512 + lane * 16);
    const uint4 cw = *(const uint4*)(tile + (w * 3 + 2) * 512 + lane * 16);
    const int2 hd = *(const int2*)(tile + CT_DATA);
    const uint32_t b4 = (uint32_t)hd.x * 0x01010101u;
    const uint32_t lw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    const uint32_t cs[4] = {cw.x, cw.y, cw.z, cw.w};
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        const uint32_t C = cs[s];
        const uint32_t h0 = ((C & 0x07070707u) + b4) | ((C << 4) & 0x80808080u);
        const uint32_t h1 = (((C >> 4) & 0x07070707u) + b4) | (C & 0x80808080u);
        A[s][0] = prmt32(lw[2 * s], h0, 0x5140); A[s][1] = prmt32(lw[2 * s], h0, 0x7362);
        A[s][2] = prmt32(lw[2 * s + 1], h1, 0x5140); A[s][3] = prmt32(lw[2 * s + 1], h1, 0x7362);
    }
    const uint32_t me = (uint32_t)(w | (lane << 3));
    for (int r = 0; r < hd.y; r++) {
        const uint32_t rec = *(const uint32_t*)(tile + CT_DATA + 16 + r * 4);
        if ((rec & 0xFFu) == me) {
            const uint32_t sel = (rec >> 8) & 15u;            // j | s << 2
            const uint32_t sh = (rec & 0x1000u) ? 24u : 8u;
            const uint32_t m = ~(0xFFu << sh), v = ((rec >> 16) & 0xFFu) << sh;
            #pragma unroll
            for (int s = 0; s < 4; s++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    if (sel == (uint32_t)(j | (s << 2))) A[s][j] = (A[s][j] & m) | v;
        }
    }
}
template <int TN, int S>
__global__ void __launch_bounds__(288, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
              float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + BBYTES;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    uint64_t* full = (uint64_t*)(smem + S * STG);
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
            const int nw0 = npre < prew ? npre : prew;
            for (int i = 0; i < nw0; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_BYTES, CT_BYTES, fb);
            }
            PDL_WAIT();
            PDL_TRIGGER();
            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_BYTES, CT_BYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }
            for (int i = npre; i < nu; i++) {
                const int slot = i % S;
                mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                const int u = u0 + i, kc = u % KC;
                const uint32_t fb = smem_u32(&full[slot]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_BYTES, CT_BYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);
            }
        }
        return;
    }
    PDL_WAIT();
    for (int i = blockIdx.x * 256 + tid; i < zn4; i += gridDim.x * 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    auto flush = [&](int rb) {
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
    uint32_t A0[4][4], A1[4][4];
    auto step = [&](uint32_t (&A)[4][4], int ii, int i0) {
        const int slot = ii % S;
        mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
        const unsigned char* tp = smem + slot * STG;
        ct_decode(tp, warp, lane, A);
        const uint32_t b0 = smem_u32(tp + CT_SLOT);
        wg_fence();
        #pragma unroll
        for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
        wg_commit();
        wg_wait<1>();
        if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
    };
    int i = 0;
    for (int u = u0; u < u1;) {
        const int rb = u / KC;
        const int seg_end = min(u1, (rb + 1) * KC);
        const int i0 = i;
        for (; u + 1 < seg_end; u += 2, i += 2) { step(A0, i, i0); step(A1, i + 1, i0); }
        if (u < seg_end) { step(A0, i, i0); ++u; ++i; }
        wg_wait<0>();
        if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
        flush(rb);
    }
}
template <int TN, int S>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew) {
    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + 1024;
    auto k = wgemmc_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);
}
void wgemmc(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
            int64_t prew) {
    float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
    int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
    int T = x.size(0), K = x.size(1);
    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
    if (TN == 8) wgemmc_launch<8, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemmc_launch<16, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemmc_launch<24, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemmc_launch<32, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
}
'''
anchor = "\n\n// ---------------------------------------------------------------------------------------------\n// moeL (T > 32)"
sub1(anchor, "\n" + CU + anchor)
sub1('CPP_SRC = """\n', 'CPP_SRC = """\nvoid wgemmc(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);\n')
sub1('"moeL", "moeprep", "cvt_bf16"],', '"moeL", "moeprep", "cvt_bf16", "wgemmc"],')

# python: compressor (from dev/ctile.py), prepare, kernel_fn
ct = open("/home/ubuntu/okc-work/muse_decode_layer/dev/ctile.py").read()
i0 = ct.index("CT_DATA = 12288")
i1 = ct.index('if __name__ == "__main__":')
ctpy = ct[i0:i1].replace("def compress(", "def _ct_compress(").replace("def decompress(", "def _ct_decompress(").replace("decompress(out, N, K)", "_ct_decompress(out, N, K)").replace("_lane_index(", "_ct_lane_index(")
sub1("\n\ndef _residual_coefficients(gate):", "\n\n# 12-bit lossless weight tiles for wgemmc (layout in the CUDA comment above wgemmc_kernel)\n" + ctpy.rstrip() + "\n\n\ndef _residual_coefficients(gate):")
sub1('''        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),''', '''        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),
        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),
        "o_c": _ct_compress(weights["o"].contiguous()),
        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),
        "unpooler_c": _ct_compress(weights["unpooler"].contiguous()),''')
sub1('''        ext.wgemm(st["qkv_t"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 6)''',
     '''        ext.wgemmc(st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 8)''')
sub1('''        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], 6)''',
     '''        ext.wgemmc(st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], 8)''')
sub1('''        ext.wgemm(st["pr_t"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)''',
     '''        ext.wgemmc(st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)''')
sub1('''        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)''',
     '''        ext.wgemmc(st["unpooler_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)''')
open(OUT, "w").write(s)
print("wrote", OUT)
