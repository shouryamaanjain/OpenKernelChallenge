# v622 = v621 with a wider ADP threshold table and D1F_PAD (bit 14): the 3-stage D1F launch requests the 6-slot ring's dynamic
# shared memory (diagnostic: carveout / occupancy cost of a big ring alone).
src = open("sub_v621.py").read()
def rep1(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:90])
    src = src.replace(old, new)
rep1("    const int thr_[8] = {0, 0, 2000, 3000, 4000, 5000, 6000, 1 << 30};\n",
     "    const int thr_[8] = {0, 0, 4000, 6000, 8000, 10000, 14000, 1 << 30};\n")
rep1("  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  cudaLaunchKernelEx(&cfg, kern, p, (int)chunk);\n}\nvoid run_lean8s(",
     "  if ((pt_prefetch & 16384) && l1st == 3 && window == 0 && B == 1) { cfg.dynamicSmemBytes = smem + 3 * (TILE * 256 + 2 * TILE * 4); }   // D1F_PAD (diagnostic)\n"
     "  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cfg.dynamicSmemBytes);\n  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  cudaLaunchKernelEx(&cfg, kern, p, (int)chunk);\n}\nvoid run_lean8s(")
rep1("D1F_ADP = 0               # decode1 full (D1F) adaptive depth: 0 off; 1..7 = late threshold {0, 2000, 3000, 4000, 5000, 6000, never} cycles (bits 7-9)\n",
     "D1F_ADP = 0               # decode1 full (D1F) adaptive depth: 0 off; 1..7 = late threshold {0, 4000, 6000, 8000, 10000, 14000, never} cycles (bits 7-9)\n"
     "D1F_PAD = False           # diagnostic: the 3-stage D1F launch requests the 6-slot ring's shared memory (bit 14)\n")
rep1("                  | ((({5: 1073741824, 6: 4096}.get(D1F_ST, 0)) if not D1F_ADP else ((D1F_ADP & 7) << 7)) if _d1fst else 0)\n",
     "                  | ((({5: 1073741824, 6: 4096}.get(D1F_ST, 0)) if not D1F_ADP else ((D1F_ADP & 7) << 7)) if _d1fst else 0)\n"
     "                  | (16384 if (D1F_PAD and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n")
rep1('load_inline("muse_attn_v621"', 'load_inline("muse_attn_v622"')
open("sub_v622.py", "w").write(src)
print("wrote sub_v622.py")
