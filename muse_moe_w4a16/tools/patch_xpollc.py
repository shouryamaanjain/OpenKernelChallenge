"""Patch a hybrid submission's external WGS kernel with OKC_XPOLL (off unless -DOKC_XPOLL=1 or the third argument):
the x producer remembers, per phase-B job, which stages' inputs it has already seen complete (a 16-bit mask) and does
not poll them again. Why: every W2 unit of a job runs the same 16 K stages, and each stage's doneAs poll is a
GPU-scope acquire round trip (~0.7-1 us under the weight stream) on the x producer's critical path, although phase-A
outputs, once complete, never change; the first poll of a (job, stage) already ordered the TMA reads of that data.
usage: python tools/patch_xpollc.py in.py out.py [default]"""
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
    "#ifndef OKC_XPOLL\n#define OKC_XPOLL %d  // WGS: x producer skips re-polling phase-B stages it saw complete (tools/patch_xpollc.py)\n#endif\n"
    "#ifndef OKC_MS1\n#define OKC_MS1 1\n" % dflt)
rep("""    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;""", """    int curj = -1, npad = 8;
    uint32_t rdy = 0;  // XPOLL: phase-B stages of job curj already seen complete
    const __nv_bfloat16* jb = xsrc;""")
rep("""      if (j != curj) {
        curj = j;""", """      if (j != curj) {
        curj = j;
        rdy = 0;""")
rep("""      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32); }""",
    """      if (pb && !(OKC_WGSX & 8) && !(OKC_XPOLL && ((rdy >> st) & 1u))) {
        while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32);
        rdy |= 1u << st;
      }""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_XPOLL =", dflt)
