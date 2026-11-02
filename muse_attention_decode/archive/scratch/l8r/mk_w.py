# v495 = v493 + attn8w (verify1 full with 128-key tiles; host bit 47, Python G3_W128)
src = open("sub_v493.py").read()
def rep(a, b, cnt=1):
    global src
    assert src.count(a) == cnt, (a[:90], src.count(a))
    src = src.replace(a, b)
rep('muse_attn_v493', 'muse_attn_v495', src.count('muse_attn_v493'))
kern = open("scratch/l8r/attn8w.cu").read()
anchor = "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false>   // attn8g3 with four consumer warpgroups"
rep(anchor, kern + "\n" + anchor)
rep("""    cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem3);
    cudaFuncSetAttribute(k3, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, k3, p, (int)chunk);""", """    if (((pt_prefetch >> 47) & 1) && window == 0 && B == 1 && K == 15 && C == 4 && Hkv == 2 && page_shift == 0 && chunk <= 2 * GSW * TW) {
      const bool c11 = ((pt_prefetch >> 46) & 1) == 0 && (chunk + TW - 1) / TW * TW + 4 <= IDX11;   // 11 slots (bit 46 forces 10)
      const int gsw = c11 ? GSW11 : GSW, idxn = c11 ? IDX11 : 2 * GSW * TW;
      const size_t smemw = (size_t)gsw * GWSLOT + 6 * H_VT + (size_t)idxn * 4 + 64 * 64 + 8 * 128 + (2 * gsw + 2) * 8 + 64 + 16 * 128
                           + (c11 ? 0 : 16 * 128) + 4 * 16 * PSTR_H1 * 4;
      const bool er = (pt_prefetch >> 49) & 1;   // G3_W128_ER: V^T + slot release before the softmax
      auto kw = c11 ? (er ? attn8y_kernel<GSW11, IDX11, true> : attn8y_kernel<GSW11, IDX11>) : (er ? attn8y_kernel<GSW, 2 * GSW * TW, true> : attn8y_kernel<GSW, 2 * GSW * TW>);
      cfg.dynamicSmemBytes = smemw;
      cudaFuncSetAttribute(kw, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemw);
      cudaFuncSetAttribute(kw, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaLaunchKernelEx(&cfg, kw, p, (int)chunk);
      return;
    }
    cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem3);
    cudaFuncSetAttribute(k3, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, k3, p, (int)chunk);""")
rep("G3_OV = 0               # verify1 full (attn8g3 V1F): 1 = FA3-order consumer loop, P.V(t - 3) under softmax(t) (bit 48)",
    "G3_OV = 0               # verify1 full (attn8g3 V1F): 1 = FA3-order consumer loop, P.V(t - 3) under softmax(t) (bit 48)\n"
    "G3_W128 = False         # verify1 full on attn8y: 128-key tiles (per-tile consumer costs over twice the keys; bit 47)\n"
    "G3_W128_S10 = False     # ... with the 10-slot ring even when the chunk's entries allow 11 slots (bit 46)\n"
    "G3_W128_ER = False      # ... V^T built and the slot released before the softmax (bit 49 in the batch-1 verify-full dispatch)")
rep("                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)",
    "                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)\n"
    "                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)\n"
    "                  | ((1 << 46) if (G3_W128_S10 and headf and length == 8 and batch == 1) else 0)\n"
    "                  | ((1 << 49) if (G3_W128_ER and G3_W128 and headf and length == 8 and batch == 1) else 0)")
open("sub_v495.py", "w").write(src)
print("ok", len(src))
