"""v316 = v315 (alygg77's decode attention) with muse_bf16_proj's T = 128 dg / og kernels removed (_PX 0, PX sources
emptied: the T = 128 qkv / o-proj use the cuBLASLt picks; H200 profiles put them within ~1 us of dg / og) so the
release file with both external parts (XMOE + attention) stays under 1 MB.
usage: python dev/build_v316.py   (reads sub_v315.py, writes sub_v316.py)"""
import re
SRC, OUT = "sub_v315.py", "sub_v316.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep('_PX = int(os.environ.get("MUSE_PX", "3"))', '_PX = int(os.environ.get("MUSE_PX", "0"))')
for name in ("PX_SRC", "PX_CPP"):
    m = re.search(r'^' + name + r' = r?("""|\'\'\')', s, re.M)
    assert m, name
    q = m.group(1)
    a = m.start()
    b = s.index(q, m.end()) + 3
    s = s[:a] + name + ' = ""   # v316: removed (T = 128 qkv / o-proj on cuBLASLt)' + s[b:]
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
