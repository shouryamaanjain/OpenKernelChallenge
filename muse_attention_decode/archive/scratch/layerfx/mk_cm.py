# MUSE_LV8_CM 1: lean8s (v1 s) launched with the qkv GEMV's shared-memory carveout (_QCARVE) so its CTAs can co-reside with the
# qkv kernel under PDL. The carveout rides in run_lean8s's var argument: bit 15 = set, bits 16-22 = percent; bits 0-14 = VAR.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:90])
    s = s.replace(old, new)
rep('cudaLaunchAttribute at[2];\nat[0].id = cudaLaunchAttributeClusterDimension;\nat[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;\n'
    'at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;\n'
    'cfg.attrs = at;\ncfg.numAttrs = 2;\n'
    'auto kern = var == 67 ? lv::lean8s_kernel<67> : var == 3 ? lv::lean8s_kernel<3> : var == 2 ? lv::lean8s_kernel<2> : var == 1 ? lv::lean8s_kernel<1> : lv::lean8s_kernel<0>;',
    'cudaLaunchAttribute at[3];\nat[0].id = cudaLaunchAttributeClusterDimension;\nat[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;\n'
    'at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;\n'
    'cfg.attrs = at;\ncfg.numAttrs = 2;\n'
    'if ((var >> 15) & 1) { at[2].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[2].val.sharedMemCarveout = (unsigned)((var >> 16) & 127); cfg.numAttrs = 3; }\n'
    'const int64_t vk = var & 32767;\n'
    'auto kern = vk == 67 ? lv::lean8s_kernel<67> : vk == 3 ? lv::lean8s_kernel<3> : vk == 2 ? lv::lean8s_kernel<2> : vk == 1 ? lv::lean8s_kernel<1> : lv::lean8s_kernel<0>;')
rep('load_inline("muse_layer_v338_lv_fxs",', 'load_inline("muse_layer_v338_lv_fxs3",')
rep('_LV8_VAR = int(os.environ.get("MUSE_LV8_VAR", "3"))\n',
    '_LV8_VAR = int(os.environ.get("MUSE_LV8_VAR", "3"))\n_LV8_CM = int(os.environ.get("MUSE_LV8_CM", "0"))   # 1: lean8s launched with the qkv carveout (_QCARVE)\n')
rep('cfg["sm_scale"] * cfg["qk_scale_factor"], _LV8_VAR)',
    'cfg["sm_scale"] * cfg["qk_scale_factor"], _LV8_VAR | (((1 << 15) | (_QCARVE << 16)) if _LV8_CM else 0))')
open(dst, "w").write(s)
print("ok", len(s))
