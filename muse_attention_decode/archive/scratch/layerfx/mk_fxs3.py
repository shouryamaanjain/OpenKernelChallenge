# MUSE_A_FXS 3 / 4: the d16s FX instance (as FXS 1 / 2) launched with the qkv GEMV's shared-memory carveout (_QCARVE), so its
# CTAs can co-reside with the qkv kernel under PDL (a mismatched carveout config keeps them off busy SMs). d32s stays on A7.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:90])
    s = s.replace(old, new)
rep('cudaLaunchAttribute at[2];\nat[0].id = cudaLaunchAttributeClusterDimension;\nat[0].val.clusterDim.x = C;',
    'cudaLaunchAttribute at[3];\nat[0].id = cudaLaunchAttributeClusterDimension;\nat[0].val.clusterDim.x = C;')
rep('p.pt_prefetch = pt_prefetch & 1;\ncudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n'
    'cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n'
    '{ const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kern, p, (int)chunk);',
    'p.pt_prefetch = pt_prefetch & 1;\ncudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n'
    'cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n'
    'if ((pt_prefetch >> 48) & 1) { at[cfg.numAttrs].id = cudaLaunchAttributePreferredSharedMemoryCarveout; '
    'at[cfg.numAttrs].val.sharedMemCarveout = (unsigned)((pt_prefetch >> 49) & 127); cfg.numAttrs++; }\n'
    '{ const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kern, p, (int)chunk);')
rep('fxs = bool(_A_FXS and L == 1 and window and B in (16, 32) and ps == 1',
    'fxs = bool(_A_FXS and L == 1 and window and B in ((16,) if _A_FXS >= 3 else (16, 32)) and ps == 1')
rep('| (((1024 | (1 << 46) | ((1 << 47) if _A_FXS == 2 else 0)) if fxs else 0))',
    '| (((1024 | (1 << 46) | ((1 << 47) if _A_FXS in (2, 4) else 0) | (((1 << 48) | (_QCARVE << 49)) if _A_FXS >= 3 else 0)) if fxs else 0))')
rep('_ATTN_NAME = "muse_layer_v375_attn_fxs"\n', '_ATTN_NAME = "muse_layer_v375_attn_fxs3"\n')
open(dst, "w").write(s)
print("ok", len(s))
