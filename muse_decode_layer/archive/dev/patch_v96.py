"""v96 = v94 + the T <= 32 o-proj GEMV L2-prefetches the first tiles of the pooler GEMV's per-CTA ranges (evict_last)
once its own last weight tile is requested: the pooler's first weights stream during the o-proj tail + boundary
(DRAM mostly idle there) instead of after."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
rep("""wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew) {""",
"""wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const unsigned char* __restrict__ pfw, int pfU, int pfn) {""")
rep("""                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * ABYTES, ABYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + ABYTES), &xmap, kc * 64, 0, fb);
            }
        }
        return;
    }""", """                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * ABYTES, ABYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + ABYTES), &xmap, kc * 64, 0, fb);
            }
            if (pfn > 0) {
                // the next GEMV's (12-bit pooler, 13312-byte tile stride, 12416 bytes per tile) first tiles of the
                // same CTA index into L2, kept there (evict_last) until the pooler's own TMA copies read them
                const int pu0 = (int)((long)pfU * blockIdx.x / gridDim.x), pu1 = (int)((long)pfU * (blockIdx.x + 1) / gridDim.x);
                const int n = pfn < pu1 - pu0 ? pfn : pu1 - pu0;
                uint64_t pol;
                asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
                for (int i = 0; i < n; i++)
                    asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                                 :: "l"(pfw + (size_t)(pu0 + i) * 13312), "r"(12416), "l"(pol) : "memory");
            }
        }
        return;
    }""")
rep("""static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew) {""", """static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew, const unsigned char* pfw, int pfU, int pfn) {""")
rep("""    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);
}
void wgemm(""", """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, pfw, pfU, pfn);
}
void wgemm(""")
rep("""void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew) {""", """void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor pfw, int64_t pfU, int64_t pfn) {
    const unsigned char* pfp = pfn > 0 ? (const unsigned char*)pfw.data_ptr() : nullptr;""")
for TN, S in ((8, 8), (8, 6), (16, 6), (24, 6), (32, 6)):
    old = f"wgemm_launch<{TN}, {S}>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);"
    if src.count(old) == 1:
        src = src.replace(old, f"wgemm_launch<{TN}, {S}>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, pfp, (int)pfU, (int)pfn);")
assert "(int)prew);" not in src.split("void wgemm(")[1].split("}")[0] if "void wgemm(" in src else True
rep("""void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);""",
    """void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor pfw, int64_t pfU, int64_t pfn);""")
# Python calls
rep("""        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((3 << 16) if (T <= 8 and window) else 0))""",
    """        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((3 << 16) if (T <= 8 and window) else 0),
                  st["pr_c"][0], (D_EXPERT + 2 * N_EXPERTS) // 128 * (HIDDEN // 64), _PFPOOL)""")
rep("""        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)""",
    """        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, _NOZERO[0], 0, 0)""")
rep("""_OPREW = int(os.environ.get("MUSE_OPREW", "6"))""", """_OPREW = int(os.environ.get("MUSE_OPREW", "6"))
_PFPOOL = int(os.environ.get("MUSE_PFPOOL", "12"))   # pooler tiles per CTA L2-prefetched by the o-proj GEMV (T <= 32)""")
src = src.replace("muse_layer_v94", "muse_layer_v96")
open(sys.argv[2], "w").write(src)
print("ok")
