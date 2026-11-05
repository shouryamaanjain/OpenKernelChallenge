"""Patch a hybrid submission's external WGS kernel with OKC_BARREL (off unless -DOKC_BARREL=1 or the third argument):
the grid barrier's arrival is one atom.acq_rel.gpu add instead of __threadfence() (fence.sc.gpu) + a relaxed
atomicAdd. The CTA barrier just before orders every thread's phase-B stores ahead of thread 0, so the atomic's
release half (cumulative) publishes them; its acquire half and the later ld.acquire polls order the final pass's
reads. Why: the sequentially consistent fence is the most expensive fence form and sits on the kernel's end path.
usage: python tools/patch_barrel.py in.py out.py [default]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_MS1\n#define OKC_MS1 1\n",
    "#ifndef OKC_BARREL\n#define OKC_BARREL %d  // WGS: grid-barrier arrival as one acq_rel atomic (tools/patch_barrel.py)\n#endif\n"
    "#ifndef OKC_MS1\n#define OKC_MS1 1\n" % dflt)
rep("""    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);""", """    int* bc = p.ctr + 4 + (S.gen & 1);
#if OKC_BARREL
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\\n" : "=r"(old) : "l"(bc) : "memory");
#else
    __threadfence();
    const int old = atomicAdd(bc, 1);
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_BARREL =", dflt)
