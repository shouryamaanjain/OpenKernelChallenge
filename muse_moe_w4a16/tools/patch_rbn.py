"""Patch a hybrid submission's external WGS kernel with OKC_RBN (2 = unchanged unless -DOKC_RBN=k or the third
argument): a split unit's finisher reads back its summed partials k n-tiles at a time (all k loads in flight before
their zeroing stores and epilogues) instead of 2. Why: the read-back is ntt / 2 serialized L2 round trips under the
weight stream (the next batch's loads cannot pass the previous batch's stores: they may alias), and phase B's
designated finisher runs it as the last thing of its CTA, on the kernel's end path (alygg77's notes: a finisher costs
3.6-4.4 us, 1.5-2.2 of them read-back). Registers: k float4 per thread (k = 4: 16).
usage: python tools/patch_rbn.py in.py out.py [default]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 2
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_MS1\n#define OKC_MS1 1\n",
    "#ifndef OKC_RBN\n#define OKC_RBN %d  // WGS: n-tiles per finisher read-back batch (tools/patch_rbn.py)\n#endif\n"
    "#ifndef OKC_MS1\n#define OKC_MS1 1\n" % dflt)
rep("""  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < 2; ++k)""", """  for (int nt0 = 0; nt0 < ntt; nt0 += OKC_RBN) {
    float4 v[OKC_RBN];
#pragma unroll
    for (int k = 0; k < OKC_RBN; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < OKC_RBN; ++k)""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_RBN =", dflt)
