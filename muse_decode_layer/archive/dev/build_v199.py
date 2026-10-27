"""v199 = base + moe8's idle producer warp warms the unpooler weights (rows < 1024 tiles, 8 MB) into L2 at T <= 8
(dev/make_m8uw.py -> dev/moe8_src_uw.py). Knob _M8UW (env MUSE_M8UW, default 1). python build_v199.py base out tag"""
import re, subprocess, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC, OUT, TAG = sys.argv[1:4]
subprocess.run([sys.executable, D + "dev/build_m8swap.py", SRC, OUT, TAG, "moe8_src_uw"], check=True)
s = open(OUT).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep('cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run"],', 'cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8_warm"],')
rep("""          if _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"])""", """          if _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod()
            # v199: the idle producer warps warm the unpooler's tiles (rows < nf) into L2 for the next kernel
            m8.moe8_warm(st["unpooler_t"], (nf // 128) * (D_EXPERT // 64) * 16384 if (_M8UW and T <= 8) else 0)
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"])""")
rep("""_UCZ = int(os.environ.get("MUSE_UCZ", "1"))""", """_M8UW = int(os.environ.get("MUSE_M8UW", "1"))   # T <= 8: moe8 warms the unpooler weights into L2 (v199)
_UCZ = int(os.environ.get("MUSE_UCZ", "1"))""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
