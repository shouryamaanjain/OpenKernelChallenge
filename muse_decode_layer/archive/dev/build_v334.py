"""v334 = v331 + LFTRIG: the XMOE combine kernel (okc::lfin_kernel) releases its dependents at entry, so the T 17..32
unpooler (wq, PDL with pre-wait weight prefetch) launches while lfin runs (lfin has only T CTAs) instead of after it
completes; the unpooler still waits for lfin's completion before reading its output. Knob _X_LFTRIG (MUSE_LFTRIG,
default 1) -> -DOKC_LFTRIG (XMOE module keyed by it).
usage: python dev/build_v334.py   (reads sub_v331.py, writes sub_v334.py)"""
SRC, OUT = "sub_v331.py", "sub_v334.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("""  for (int s = 0; s < 8; ++s) w[s] = __ldg(tw + tk * 8 + s);
  asm volatile("griddepcontrol.wait;\\n" ::: "memory");""",
    """  for (int s = 0; s < 8; ++s) w[s] = __ldg(tw + tk * 8 + s);
#if OKC_LFTRIG
  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");   // v334: the unpooler prefetches during lfin
#endif
  asm volatile("griddepcontrol.wait;\\n" ::: "memory");""")
rep("_X_CUDA_SRC = r'''\n", "_X_CUDA_SRC = r'''\n#ifndef OKC_LFTRIG\n#define OKC_LFTRIG 1\n#endif\n")
rep("""    xe = _X__ext(tuple(_X__main_defines(xs["sfx"])) + xs["sfx"])""",
    """    xsf = xs["sfx"] + (("-DOKC_LFTRIG=0",) if (not _X_LFTRIG and xs["sfx"]) else ())   # v334
    xe = _X__ext(tuple(_X__main_defines(xsf)) + xsf)""")
rep('_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))',
    '_X_LFTRIG = int(os.environ.get("MUSE_LFTRIG", "1"))   # v334: lfin releases the unpooler at entry\n_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
