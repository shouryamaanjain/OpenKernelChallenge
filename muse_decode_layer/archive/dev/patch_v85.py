"""v85 = v84 + co-residence of the q_len-1 attention with the qkv GEMV: wgemmc gets a max shared-memory carveout and,
when prew >> 24 is set, a ring short enough (TN 8/16/24/32: 10/9/8/7 stages) that one attention CTA (~80 KB) fits
beside it; the attention kernel also asks for the max carveout. The attention CTAs then launch right after the GEMV's
PDL trigger and gather their first KV tiles while it streams."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
rep("""    auto k = wgemmc_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);""",
"""    auto k = wgemmc_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);""")
rep("""    if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""",
"""    // prew >> 24: leave room for one ~80 KB attention CTA per SM (the qkv GEMV in front of the q_len-1 attention)
    const bool cor = (prew >> 24) != 0;
    prew &= 0xffffff;
    if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 16) {
        if (cor) wgemmc_launch<16, 9>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
        else wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    } else if (TN == 24) {
        if (cor) wgemmc_launch<24, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
        else wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    } else {
        if (cor) wgemmc_launch<32, 7>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
        else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    }""")
rep("""  auto kern = attn_kernel<1>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);""",
"""  auto kern = attn_kernel<1>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);""")
rep("""        ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 10)""",
    """        ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 10 | ((1 << 24) if (L == 1 and _COR) else 0))""")
rep("""def kernel_fn(data, st):""", """_COR = int(os.environ.get("MUSE_COR", "1"))  # qkv GEMV leaves room for a co-resident q_len-1 attention CTA


def kernel_fn(data, st):""")
src = src.replace("muse_layer_v84", "muse_layer_v85")
open(sys.argv[2], "w").write(src)
print("ok")
