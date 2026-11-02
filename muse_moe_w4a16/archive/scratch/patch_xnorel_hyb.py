"""TIMING ONLY (racy): OKC_XNOREL=1 in a hybrid's _X_CUDA_SRC: the WGS unit-end GPU-scope releases (kind-1 doneAs,
kind-2 split counts, the split finisher's doneAs) become relaxed reductions. usage: in.py out.py"""
import sys
full = open(sys.argv[1]).read()
a = full.index("\n_X_CUDA_SRC = r'''") + 1
b = full.index("\n'''", a) + 1
src = full[a:b]
n0 = src.count('red.release.gpu.global.add.s32 [%0], %1;\\n')
src = src.replace("#define OKC_NOFENCE 1", "#define OKC_NOFENCE 1\n#ifndef OKC_XNOREL\n#define OKC_XNOREL 0\n#endif\n"
                  "#if OKC_XNOREL\n#define XREL_ADD \"red.relaxed.gpu.global.add.s32 [%0], %1;\\n\"\n#else\n"
                  "#define XREL_ADD \"red.release.gpu.global.add.s32 [%0], %1;\\n\"\n#endif", 1)
# only inside wgs_flush (the unit-end publications)
i0 = src.index("__device__ __forceinline__ void wgs_flush(")
i1 = src.index("// one segment (stages [s0, s1) of unit u)", i0)
body = src[i0:i1]
k = body.count('"red.release.gpu.global.add.s32 [%0], %1;\\n"')
body = body.replace('"red.release.gpu.global.add.s32 [%0], %1;\\n"', 'XREL_ADD')
src = src[:i0] + body + src[i1:]
print("releases in src", n0, "replaced in wgs_flush", k)
out = full[:a] + src + full[b:]
compile(out, sys.argv[2], "exec")
open(sys.argv[2], "w").write(out)
