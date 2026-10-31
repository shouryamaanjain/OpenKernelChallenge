"""v317 = v316 + the external attention's build keyed by its PDL trigger mode (_A7_A7_EARLY read at call time; a probe
can compile both and switch per variant). Default unchanged (early trigger).
usage: python dev/build_v317.py   (reads sub_v316.py, writes sub_v317.py)"""
SRC, OUT = "sub_v316.py", "sub_v317.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("_A7__ATT7 = None\n", "_A7__ATT7 = {}\n")
rep("""def _A7__att7():
    global _A7__ATT7
    if _A7__ATT7 is None:""", """def _A7__att7(early=None):
    e = int(bool(_A7_A7_EARLY if early is None else early))
    if e not in _A7__ATT7:""")
rep('_A7__ATT7 = load_inline(name=f"muse_layer_a7_e{int(bool(_A7_A7_EARLY))}_{arch}"',
    '_A7__ATT7[e] = load_inline(name=f"muse_layer_a7_e{e}_{arch}"')
rep('extra_cuda_cflags=[f"-DOKC_A7EARLY={int(bool(_A7_A7_EARLY))}",', 'extra_cuda_cflags=[f"-DOKC_A7EARLY={e}",')
rep("    return _A7__ATT7\n", "    return _A7__ATT7[e]\n")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()))
