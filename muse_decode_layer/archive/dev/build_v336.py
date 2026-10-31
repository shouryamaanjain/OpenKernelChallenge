"""v336 = v334 + XTRIG: the XMOE kernel releases its dependent (lfin) right after its own PDL wait (persistent grid, all
CTAs resident; v327's trigger without its lfin dry pass), so lfin and -- via v334's LFTRIG -- the T 17..32 wq unpooler
launch while XMOE's straggler CTAs still run; the unpooler prefetches its weights during the XMOE tail.
Knob _X_XTRIG (MUSE_XTRIG, default 1) -> -DOKC_XTRIG.
usage: python dev/build_v336.py   (reads sub_v334.py, writes sub_v336.py)"""
SRC, OUT = "sub_v334.py", "sub_v336.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("""DBG(0);
asm volatile("griddepcontrol.wait;\\n" ::: "memory");
#if OKC_WS
if (tid >= NT) { ws_helper(""", """DBG(0);
asm volatile("griddepcontrol.wait;\\n" ::: "memory");
#if OKC_XTRIG
if (p.lfin) asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");   // v336: lfin may launch
#endif
#if OKC_WS
if (tid >= NT) { ws_helper(""")
rep("_X_CUDA_SRC = r'''\n#ifndef OKC_LFTRIG\n", "_X_CUDA_SRC = r'''\n#ifndef OKC_XTRIG\n#define OKC_XTRIG 1\n#endif\n#ifndef OKC_LFTRIG\n")
rep("""    xsf = xs["sfx"] + (("-DOKC_LFTRIG=0",) if (not _X_LFTRIG and xs["sfx"]) else ())   # v334""",
    """    xsf = xs["sfx"] + (("-DOKC_LFTRIG=0",) if (not _X_LFTRIG and xs["sfx"]) else ())   # v334
    xsf = xsf + (("-DOKC_XTRIG=0",) if (not _X_XTRIG and xs["sfx"]) else ())   # v336""")
rep('_X_LFTRIG = int(os.environ.get("MUSE_LFTRIG", "1"))',
    '_X_XTRIG = int(os.environ.get("MUSE_XTRIG", "1"))   # v336: XMOE releases lfin after its own wait\n_X_LFTRIG = int(os.environ.get("MUSE_LFTRIG", "1"))')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
