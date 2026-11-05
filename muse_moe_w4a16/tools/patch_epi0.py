"""EPI0 (TIMING ONLY, wrong results: never submit): the external WGS kernel's unit epilogues (wgs_epi_tile) return at
entry. -DOKC_EPI0=1 skips phase A's (SwiGLU + h stores into xB), =2 phase B's (y stores), =3 both. Splits, flushes,
releases and dependency waits are unchanged, so the phase order stays as in production: the difference to the base
bounds what moving the epilogue off the consumer warpgroups (an epilogue warpgroup) could gain.
Hybrid file, _X_CUDA_SRC only; default 0: compiles as before.
usage: python tools/patch_epi0.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_EPI0\n#define OKC_EPI0 0  // tools/patch_epi0.py (TIMING ONLY)\n#endif")
rep("""__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;""",
    """__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  if (OKC_EPI0 & (PB ? 2 : 1)) return;  // EPI0: timing-only bound (no epilogue)
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
