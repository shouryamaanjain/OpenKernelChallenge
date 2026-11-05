"""DMASK: the external WGS kernel's x producer polls a phase-B job's 16 stage counters (doneAs[j * 16 .. + 15], one
64-B line) with four vector acquire loads and keeps a mask of the stages already complete, so the stages of a job whose
phase-A inputs finished long ago need no per-stage acquire round trip (each queued behind the SM's in-flight weight
bytes); an incomplete stage re-polls the line. Acquire semantics as before: a stage's x TMA is issued only after an
acquire load observed its counter at the target. -DOKC_DMASK=1 (default 0: as before). Hybrid file, _X_CUDA_SRC only.
usage: python tools/patch_dmask.py in.py out.py"""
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
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_DMASK\n#define OKC_DMASK 0  // tools/patch_dmask.py: phase-B stage counters polled per job line, completed stages cached\n#endif")
rep("""    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;""", """    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#if OKC_DMASK
    uint32_t dmask = 0u;  // DMASK: stages of job curj whose phase-A inputs were seen complete (acquire)
#endif""")
rep("""      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;""", """      if (j != curj) {
        curj = j;
#if OKC_DMASK
        dmask = 0u;
#endif
        npad = ((S.jC[j] + 7) >> 3) << 3;""")
rep("""      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32); }""",
    """#if OKC_DMASK
      if (pb && !(OKC_WGSX & 8)) {
        while (!((dmask >> st) & 1u)) {
          const int tgt = OKC_XREL ? 32 : 8;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            int c0, c1, c2, c3;
            asm volatile("ld.acquire.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];\\n"
                         : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3) : "l"(p.doneAs + j * 16 + 4 * q) : "memory");
            dmask |= ((c0 >= tgt) ? 1u : 0u) << (4 * q) | ((c1 >= tgt) ? 1u : 0u) << (4 * q + 1) |
                     ((c2 >= tgt) ? 1u : 0u) << (4 * q + 2) | ((c3 >= tgt) ? 1u : 0u) << (4 * q + 3);
          }
          if (!((dmask >> st) & 1u)) __nanosleep(32);
        }
      }
#else
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32); }
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
