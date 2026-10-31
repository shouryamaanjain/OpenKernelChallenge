"""v299 = v298 + _QWC32: the qkv GEMV for 8 < T <= 32 on wgemmc (12-bit, mma.sync consumers via _WCMS) into the
zero-at-rest fp32 accumulator st["qkvf"] (now sized for 32 tokens); the attention stages fp32 qkv (p.qf, as _QWC at
T <= 8) and the o-proj re-zeroes the accumulator through its zbuf. Default off (probe knob).
usage: python dev/build_v299.py   (reads sub_v298.py, writes sub_v299.py)"""
SRC, OUT = "sub_v298.py", "sub_v299.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep('    st["qkvf"] = torch.zeros(8 * QKV_N, device=dev, dtype=torch.float32)',
    '    st["qkvf"] = torch.zeros(32 * QKV_N, device=dev, dtype=torch.float32)   # (v299: 32 tokens)')
rep("_QWC = 0   #", "_QWC32 = int(os.environ.get(\"MUSE_QWC32\", \"0\"))   # v299: qkv on wgemmc (fp32 accumulator, mma.sync consumers) for _QWC32 <= T <= 32 (0: off)\n_QWC = 0   #")
rep("""        if _QWC and T <= 8:   # v239: qkv on wgemmc into the zero-at-rest fp32 accumulator; the attention reads fp32
            qkv_bf = st["qkvf"][:T * QKV_N].view(T, QKV_N)
            qz = st["qkvf"][:T * QKV_N]
            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0], _QWC_PREW, st["nozi"])""",
"""        if (_QWC and T <= 8) or (_QWC32 and T > 8 and T >= _QWC32):   # v239 / v299: qkv on wgemmc into the zero-at-rest fp32 accumulator; the attention reads fp32
            qkv_bf = st["qkvf"][:T * QKV_N].view(T, QKV_N)
            qz = st["qkvf"][:T * QKV_N]
            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0],
                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20), st["nozi"])""")
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
