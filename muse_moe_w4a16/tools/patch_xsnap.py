"""XSNAP: the external WGS kernel's x producer (one lane) polled phase B's per-stage readiness (doneAs[j * 16 + st] == 8)
with one acquire load per stage: one L2 round trip behind the SM's in-flight weights for every stage, back to back at
the A->B transition and at every job switch (each stage's x TMA waits for its own poll). XSNAP reads the job's 16
counters at once (4 x ld.acquire.gpu.v4, one round trip) into a 16-bit ready mask; a stage whose bit is set needs no
poll, and the snapshot is refreshed only when the needed stage is not ready yet. The TMA of a stage still follows an
acquire load that saw its counter complete. Hybrid file, _X_CUDA_SRC only; -DOKC_XSNAP=1 (default 0).
usage: python tools/patch_xsnap.py in.py out.py"""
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


rep("#ifndef OKC_FIN2\n#define OKC_FIN2 0", "#ifndef OKC_XSNAP\n#define OKC_XSNAP 0  // tools/patch_xsnap.py\n#endif\n#ifndef OKC_FIN2\n#define OKC_FIN2 0")
rep("""    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;""", """    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
    uint32_t rmask = 0u;  // XSNAP: phase-B stages of job curj known complete (bit st)""")
rep("""      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32); }""",
    """#if OKC_XSNAP
      if (pb && !(OKC_WGSX & 8)) {
        constexpr int need = OKC_XREL ? 32 : 8;
        // the job's 16 stage counters in one round trip; refreshed only while this stage is not complete
        while (!((rmask >> st) & 1u)) {
          const int* cp = p.doneAs + j * 16;
          int c[16];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            asm volatile("ld.acquire.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];\\n"
                         : "=r"(c[4 * q]), "=r"(c[4 * q + 1]), "=r"(c[4 * q + 2]), "=r"(c[4 * q + 3]) : "l"(cp + 4 * q) : "memory");
          uint32_t m = 0u;
#pragma unroll
          for (int q = 0; q < 16; ++q) m |= (c[q] >= need ? 1u : 0u) << q;
          rmask = m;
          if (!((rmask >> st) & 1u)) __nanosleep(32);
        }
      }
#else
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32); }
#endif""")
# the mask belongs to one job: reset it where the producer switches jobs
rep("""      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;""", """      if (j != curj) {
        curj = j;
        rmask = 0u;  // (XSNAP)
        npad = ((S.jC[j] + 7) >> 3) << 3;""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
