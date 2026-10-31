"""v320 = v318 + the 12-bit o-proj (wgemmc on st["o_c"]) for 8 < T <= 32 (_OPC32): 25% fewer o-proj bytes contend with
the attention's KV reads during its pre-wait prefetch and stream after it (alygg77's T 16 / 32 o-proj is 12-bit).
usage: python dev/build_v320.py   (reads sub_v318.py, writes sub_v320.py)"""
SRC, OUT = "sub_v318.py", "sub_v320.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("""        elif _OPC and T <= 8:   # 12-bit o-proj (v193): smaller ring, so the early-launched pooler fits beside it""",
    """        elif (_OPC and T <= 8) or (_OPC32 and 8 < T <= 32):   # 12-bit o-proj (v193; v320: 8 < T <= 32 too)""")
rep('_OPREW = int(os.environ.get("MUSE_OPREW", "6"))', '_OPREW = int(os.environ.get("MUSE_OPREW", "6"))\n_OPC32 = int(os.environ.get("MUSE_OPC32", "1"))   # v320: 8 < T <= 32 o-proj on the 12-bit wgemmc')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()))
