"""v429 XGRID: the XMOE launch grid as a Python knob (_XGRID, 0 = all SMs) for in-job H200 probes of fewer XMOE CTAs
(the moe session's GRID:n test: if 120 / 112 CTAs stream as fast as 132, the freed SMs start lfin / the unpooler early).
usage: python dev/build_v429.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old); assert n == cnt, (n, cnt, old[:120]); s = s.replace(old, new)


rep('''        xe.okc_run(xs["w"], scr, pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"], xs["grid"])''',
    '''        xe.okc_run(xs["w"], scr, pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"], _XGRID or xs["grid"])''')
rep('''_XRTC = {}   # v424''', '''_XGRID = int(os.environ.get("MUSE_XGRID", "0"))   # v429: XMOE grid (0 = all SMs)
_XRTC = {}   # v424''')
open(dst_f, "w").write(s)
print(dst_f, len(s.encode()))
