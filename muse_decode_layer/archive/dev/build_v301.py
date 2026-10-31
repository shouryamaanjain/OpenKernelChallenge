"""v301 = v300 + a prepare() timing print (wall time to the end of prepare, and to the cuBLASLt search start) so the
judge's log shows how close prepare is to its 300 s limit.
usage: python dev/build_v301.py   (reads sub_v300.py, writes sub_v301.py)"""
SRC, OUT = "sub_v300.py", "sub_v301.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep('''def prepare(weights):
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    ths, errs = _build_start()
''', '''def prepare(weights):
    import time as _tp
    _tp0 = _tp.time()   # v301: prepare wall time (printed at the end)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    ths, errs = _build_start()
''')
i = s.index("\ndef prepare(weights):")
j = s.index("\n    return st\n", i)
s = s[:j] + '\n    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)' + s[j:]
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
