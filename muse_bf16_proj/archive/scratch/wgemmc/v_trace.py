# harness-only trace variant (optionally on top of v_rel): clock64 stamps per unit
# g_trc[cta][i][0] = producer issue, [1] = consumer warp0 full seen, [2] = consumer warp0 decode done, [3] = warp4 full seen
# g_trc[cta][63][0] = kernel start (tid0), [63][1] = xfb seen (warp0), [63][2] = warp0 end, [63][3] = warp9 end
import os
REL = int(os.environ.get("TRC_REL", "0"))


def rep1(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80])
    return s.replace(a, b)


def patch(cu):
    if REL:
        import importlib.util
        spec = importlib.util.spec_from_file_location("vrel", os.path.join(os.path.dirname(__file__), "v_rel.py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        cu = m.patch(cu)
    cu = rep1(cu, "static int g_wgh_grid = 132;", """static int g_wgh_grid = 132;
__device__ long long g_trc[132 * 64 * 4];
DEV long long clk() { long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)); return c; }
#define TRC(i, k) g_trc[((int)blockIdx.x * 64 + (i)) * 4 + (k)] = clk()
torch::Tensor wgh_trc() { auto t = torch::empty({132 * 64 * 4}, torch::dtype(torch::kInt64).device(torch::kCUDA));
cudaMemcpyFromSymbol(t.data_ptr(), g_trc, sizeof(long long) * 132 * 64 * 4, 0, cudaMemcpyDeviceToDevice); return t; }""")
    k0 = cu.index("wgemmc_kernel(const __grid_constant__")
    pre, ker = cu[:k0], cu[k0:]
    k1 = ker.index("static void wgemmc_launch") - len("template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>\n")
    k1 = ker.rindex("template <int TN", 0, ker.index("static void wgemmc_launch"))
    ker, post = ker[:k1], ker[k1:]
    # kernel start
    ker = rep1(ker, "__syncthreads();\nif (warp == 8) {", "__syncthreads();\nif (tid == 0) TRC(63, 0);\nif (warp == 8) {")
    # producer issue stamps (all bulk_g2s sites issuing a unit index i)
    ker = ker.replace("bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb);",
                      "{ TRC(i, 0); bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb); }")
    ker = ker.replace("bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, fb);",
                      "{ TRC(i, 0); bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, fb); }")
    ker = ker.replace("bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, smem_u32(&full[i]));",
                      "{ TRC(i, 0); bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, smem_u32(&full[i])); }")
    ker = rep1(ker, "bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);",
               "{ if (i < 63) TRC(i, 0); bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb); }")
    # consumer stamps
    ker = rep1(ker, "if constexpr (XU) mbar_wait(smem_u32(xfb), 0);", "if constexpr (XU) mbar_wait(smem_u32(xfb), 0);\nif (tid == 0) TRC(63, 1);")
    dl = "ct_decode(tp, warp, lane, A);" if "if constexpr (XM) ct_decode_s" not in ker else "if constexpr (XM) ct_decode_s(smem_u32(tp), warp, lane, A); else ct_decode(tp, warp, lane, A);"
    ker = rep1(ker, """mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
const unsigned char* tp = smem + slot * STG;
""" + dl, """mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
if (ii < 63 && tid == 0) TRC(ii, 1);
if (ii < 63 && tid == 128) TRC(ii, 3);
const unsigned char* tp = smem + slot * STG;
""" + dl + """
if (ii < 63 && tid == 0) { asm volatile("" :: "r"(A[3][3]), "r"(A[0][0])); TRC(ii, 2); }""")
    ker = rep1(ker, "run(UP + r0, UP + r1);\nrun(u0, u1);", "run(UP + r0, UP + r1);\nrun(u0, u1);\nif (tid == 0) TRC(63, 2);")
    ker = rep1(ker, """if (n2 > 0) fl_drain<TN>(fl, n2 - (cdr_ ? 1 : 0), out0, out1, T, N0, N1, lane, ~0ull, n1);
}""", """if (n2 > 0) fl_drain<TN>(fl, n2 - (cdr_ ? 1 : 0), out0, out1, T, N0, N1, lane, ~0ull, n1);
}
if (lane == 0) TRC(63, 3);""")
    return pre + ker + post
