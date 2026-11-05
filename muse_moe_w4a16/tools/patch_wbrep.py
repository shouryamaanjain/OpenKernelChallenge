"""WBREP=R: the external W kernel's grid barrier releases through R replicated flags instead of 132 polls of one counter.

Every CTA's thread 0 used to arrive (fence + atomicAdd on the generation's barrier counter) and then poll that same
counter with ld.acquire until it reached G: up to 132 SMs hammering one L2 line (the D1K ssp lab showed that ~128
pollers on a few lines cost ~2% of a bs-1 call, and replicas remove it). With WBREP the last arriver (atomicAdd returned
G - 1) bumps the generation as before, fences, and stores gen + 1 into R flags (p.ctr + 136 + 32 r: one 128-B line each,
inside scratch[0]'s free range between doneA and xready); every other CTA polls flag b % R until it holds gen + 1 (the
launch generation read at entry, so the flags never need a reset). Release / acquire: the arrivals are an RMW chain on
the counter, the last arriver's fence + stores follow its atomic, the pollers' acquire loads pair with them.
-DOKC_WBREP=R (R <= 8; default 0: as before). Hybrid file, _X_CUDA_SRC only.
usage: python tools/patch_wbrep.py in.py out.py"""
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
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_WBREP\n#define OKC_WBREP 0  // tools/patch_wbrep.py: grid barrier released through R flag replicas\n#endif\n"
    "#if OKC_WBREP > 8\n#error \"WBREP <= 8\"\n#endif")
rep("""    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
#if OKC_FWARM
    S.fwarm = old < (int)gridDim.x - OKC_FWARM;
#else
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
#endif""", """    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
#if OKC_WBREP
    if (old == (int)gridDim.x - 1) {  // the last arriver releases every flag replica (gen + 1: this launch is done)
      __threadfence();
      for (int r = 0; r < OKC_WBREP; ++r) asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\\n" ::"l"(p.ctr + 136 + 32 * r), "r"(S.gen + 1) : "memory");
    }
#endif
#if OKC_FWARM
    S.fwarm = old < (int)gridDim.x - OKC_FWARM;
#elif OKC_WBREP
    { const int* fl = p.ctr + 136 + 32 * ((int)blockIdx.x % OKC_WBREP); while (ld_acquire(fl) < S.gen + 1) __nanosleep(64); }
#else
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
#endif""")
rep("""  if (fpass == 1) {
    if (tid == 0) {
      int* bc = p.ctr + 4 + (S.gen & 1);
      while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
    }""", """  if (fpass == 1) {
    if (tid == 0) {
#if OKC_WBREP
      const int* fl = p.ctr + 136 + 32 * ((int)blockIdx.x % OKC_WBREP);
      while (ld_acquire(fl) < S.gen + 1) __nanosleep(64);
#else
      int* bc = p.ctr + 4 + (S.gen & 1);
      while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
#endif
    }""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
