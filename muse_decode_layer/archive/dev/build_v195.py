"""v195 = base (v192) + moe8 with the T = 1 layer tail fused in (dev/make_m8ut.py -> dev/moe8_src_ut.py): at T = 1 (UCZ)
moe8 also runs the unpooler (z-mode, rows 0..1023) and bnd4z's combine + residual boundary after one in-kernel grid
barrier (the last CTA out does the boundary), replacing the wgemmz and bnd4z kernels. Knob _UTF (env MUSE_UTF).
python build_v195.py base out tag"""
import re, subprocess, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC, OUT, TAG = sys.argv[1:4]
subprocess.run([sys.executable, D + "dev/build_m8swap.py", SRC, OUT, TAG, "moe8_src_ut"], check=True)
s = open(OUT).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep('cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run"],', 'cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8_run_t", "moe8c_run"],')
rep("""        st["ucss"] = torch.zeros((64,), dtype=torch.float32, device=dev)       # z-mode per-route sums of squares (zero at rest)
""", """        st["ucss"] = torch.zeros((64,), dtype=torch.float32, device=dev)       # z-mode per-route sums of squares (zero at rest)
        st["m8ubar"] = torch.zeros((4,), dtype=torch.int32, device=dev)       # fused tail: grid barrier / last-CTA counters
""")
# T = 1: moe8 with the fused tail (allocates the layer outputs first), then nothing else
rep("""            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"])
            if ucz:   # the combine happens in the unpooler (z-mode) and bnd4 #2
                pass""", """            if ucz and _UTF:   # v195: moe8 runs the unpooler (z-mode) and the last boundary itself
                s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
                hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
                m8.moe8_run_t(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"],
                              st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32), _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"],
                              [st["unpooler_t"], st["ucY"], st["ucss"], st["g_postffn"], s1, st["a2"], st["b2"], st["g_next"], s2, hid,
                               ws0, st["m8ubar"], wts], st["post_w32"])
                return hid, s2, ids
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"])
            if ucz:   # the combine happens in the unpooler (z-mode) and bnd4 #2
                pass""")
rep("""_UCZ = int(os.environ.get("MUSE_UCZ", "1"))""", """_UTF = int(os.environ.get("MUSE_UTF", "1"))   # T = 1 (UCZ): the unpooler + last boundary inside moe8 (v195)
_UCZ = int(os.environ.get("MUSE_UCZ", "1"))""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
