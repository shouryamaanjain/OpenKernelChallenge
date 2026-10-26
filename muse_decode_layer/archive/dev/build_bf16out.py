"""T > 32: o-proj and unpooler GEMMs write BF16 (as SGLang's kernel keeps them); bnd5 reads BF16 b rows.
python build_bf16out.py base.py out.py tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:120])
    s = s.replace(old, new)


# 1. bnd5_kernel<TPC, BF>: b rows bf16 when BF
rep("""template <int TPC>
__global__ void __launch_bounds__(512, 1) bnd5_kernel(
        const float* __restrict__ b, int nb,""", """template <int TPC, bool BF>
__global__ void __launch_bounds__(512, 1) bnd5_kernel(
        const void* __restrict__ b_, int nb,""")
rep("""    extern __shared__ __align__(128) float rows[];   // [TPC][2][8192]: stream row, b row
    __shared__ __align__(8) uint64_t bars[2 * TPC];""", """    extern __shared__ __align__(128) float rows[];   // [TPC][2][8192]: stream row, b row (BF: bf16 in the first half)
    __shared__ __align__(8) uint64_t bars[2 * TPC];
    constexpr int EB = BF ? 2 : 4;   // bytes per b element
    const char* b = (const char*)b_;""")
rep("""                mbar_expect_tx(bb, (uint32_t)nb * 4);
                bulk_g2s(smem_u32(rows + (size_t)j * 16384 + 8192), b + (size_t)t * nb, (uint32_t)nb * 4, bb);""",
    """                mbar_expect_tx(bb, (uint32_t)nb * EB);
                bulk_g2s(smem_u32(rows + (size_t)j * 16384 + 8192), b + (size_t)t * nb * EB, (uint32_t)nb * EB, bb);""")
LOADB_OLD = "float4 bv = (e + 2048 * q < nb) ? *(const float4*)(br + 2048 * q) : make_float4(0.f, 0.f, 0.f, 0.f);"
LOADB_NEW = "float4 bv = (e + 2048 * q < nb) ? ldb<BF>(br, e + 2048 * q) : make_float4(0.f, 0.f, 0.f, 0.f);"
assert s.count(LOADB_OLD) == 2
s = s.replace(LOADB_OLD, LOADB_NEW)
s = s.replace("            const float* br = sr + 8192;\n", "            const float* br = rows + (size_t)j * 16384 + 8192;\n", 1)
rep("""        const float* sr = rows + (size_t)j * 16384 + e;
        const float* br = sr + 8192;
        float* so""", """        const float* sr = rows + (size_t)j * 16384 + e;
        const float* br = rows + (size_t)j * 16384 + 8192;
        float* so""")
rep("""    if (disc == 1 && (tid & 7) == 0) {   // the b rows are dead after this kernel: drop them from L2 unwritten""",
    """    if (disc == 1 && (tid & (BF ? 15 : 7)) == 0) {   // the b rows are dead after this kernel: drop them from L2 unwritten""")
rep("""                    if (e + 2048 * q < nb) asm volatile("discard.global.L2 [%0], 128;" :: "l"(b + (size_t)t * nb + e + 2048 * q) : "memory");""",
    """                    if (e + 2048 * q < nb) asm volatile("discard.global.L2 [%0], 128;" :: "l"(b + ((size_t)t * nb + e + 2048 * q) * EB) : "memory");""")
# helper: element i of the b row in shared memory (float4 of features i..i+3)
rep("""template <int TPC, bool BF>
__global__""", """template <bool BF>
__device__ __forceinline__ float4 ldb(const float* br, int i) {
    if constexpr (BF) {
        const uint2 u = *(const uint2*)((const __nv_bfloat16*)br + i);
        const float2 lo = __bfloat1622float2(*(const __nv_bfloat162*)&u.x), hi = __bfloat1622float2(*(const __nv_bfloat162*)&u.y);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return *(const float4*)(br + i);
    }
}
template <int TPC, bool BF>
__global__""")
# the stream-row pointer used for sv must stay sr; b reads now index from br (row base) with absolute feature index
# 2. host: dispatch on b's dtype
rep("""#define BND5_LAUNCH(P) { auto k = bnd5_kernel<P>; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \\
        launch_pdl(k, dim3(G), dim3(512), sm, st, b.data_ptr<float>(), nb,""",
    """    const bool bfb = b.scalar_type() == at::kBFloat16;
#define BND5_LAUNCH(P) { auto k = bfb ? bnd5_kernel<P, true> : bnd5_kernel<P, false>; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \\
        launch_pdl(k, dim3(G), dim3(512), sm, st, (const void*)b.data_ptr(), nb,""")
# 3. GEMM output dtypes at T > 32
rep('_LT_ODT = {"qkv": torch.bfloat16, "o": torch.float32, "unp": torch.float32, "pr": torch.float32}',
    '_LT_ODT = {"qkv": torch.bfloat16, "o": torch.bfloat16 if _BF16OUT else torch.float32, "unp": torch.bfloat16 if _BF16OUT else torch.float32, "pr": torch.float32}')
rep("_LT_ON = int(os.environ.get(\"MUSE_LT\", \"1\"))", "_LT_ON = int(os.environ.get(\"MUSE_LT\", \"1\"))")
rep("\n# pinned cuBLASLt configs (layout, 9 algo-config values) per (GEMM, T)",
    "\n_BF16OUT = 1   # T > 32: o-proj and unpooler outputs in BF16 (bnd5 reads them)\n# pinned cuBLASLt configs (layout, 9 algo-config values) per (GEMM, T)")
# muse_bf16_proj's BF16-output configs as extra candidates
rep('    ("o", 128): [(2, (66, 15, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 17, 1, 0, 0, 0, 35, 0, 3)), (0, (66, 28, 1, 0, 0, 0, 35, 0, 4))],',
    '    ("o", 128): [(2, (66, 15, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 17, 1, 0, 0, 0, 35, 0, 3)), (0, (66, 28, 1, 0, 0, 0, 35, 0, 4)), (1, (66, 18, 1, 0, 0, 4, 35, 0, 2))],')
rep('    ("o", 256): [(3, (66, 17, 1, 0, 0, 0, 35, 0, 5)), (3, (66, 18, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 17, 1, 0, 0, 0, 35, 0, 2))],',
    '    ("o", 256): [(3, (66, 17, 1, 0, 0, 0, 35, 0, 5)), (3, (66, 18, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 17, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 21, 1, 0, 0, 4, 35, 0, 2))],')
rep('    ("unp", 128): [(1, (66, 18, 1, 0, 0, 4, 35, 0, 5)), (3, (66, 17, 1, 0, 0, 5, 35, 0, 2)), (1, (66, 18, 1, 0, 0, 4, 35, 0, 3))],',
    '    ("unp", 128): [(1, (66, 18, 1, 0, 0, 4, 35, 0, 5)), (3, (66, 17, 1, 0, 0, 5, 35, 0, 2)), (1, (66, 18, 1, 0, 0, 4, 35, 0, 3)), (3, (66, 18, 1, 0, 0, 4, 35, 0, 5))],')
rep('    ("unp", 256): [(3, (66, 20, 1, 0, 0, 4, 35, 0, 5)), (1, (66, 20, 1, 0, 0, 0, 35, 0, 3)), (3, (66, 20, 1, 0, 0, 4, 35, 0, 2))],',
    '    ("unp", 256): [(3, (66, 20, 1, 0, 0, 4, 35, 0, 5)), (1, (66, 20, 1, 0, 0, 0, 35, 0, 3)), (3, (66, 20, 1, 0, 0, 4, 35, 0, 2)), (0, (66, 20, 1, 0, 0, 5, 35, 0, 2)), (1, (66, 20, 1, 0, 0, 0, 35, 0, 2))],')
# 4. kernel_fn: allocate the T > 32 o / unpooler outputs with the chosen dtype
rep('        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=torch.float32))',
    '        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["o"]))')
rep('        f = _gemm(st, "unp", moe, torch.empty((T, HIDDEN), device=dev, dtype=torch.float32))',
    '        f = _gemm(st, "unp", moe, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["unp"]))')
s = re.sub(r'"muse_layer_v\d+(_attn|_moe)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
