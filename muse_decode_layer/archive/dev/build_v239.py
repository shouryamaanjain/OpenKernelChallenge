"""v239 = v232 + knob _QWC: at T <= 8 the qkv projection runs on wgemmc (the 12-bit TMA-streaming GEMV of the pooler,
split-K with red.add into a zero-at-rest fp32 accumulator st["qkvf"]) instead of rd; the attention stages q / k / v /
gate from the fp32 rows (its existing qf path) and the o-proj's side warp re-zeroes the accumulator after its PDL wait
(the attention has completed then). H200 motivation: rd qkv at m = 1 streams ~3.1 TB/s (9.2 us for 28.3 MB), the
pooler's wgemmc ~4.2 TB/s. usage: build_v239.py sub_v232.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def sub1(text, old, new, cnt=1):
    assert text.count(old) == cnt, (old[:100], text.count(old))
    return text.replace(old, new)


s = sub1(s, """    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)""",
         """    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)
    st["qkvf"] = torch.zeros(8 * QKV_N, device=dev, dtype=torch.float32)   # v239: wgemmc qkv accumulator (zero at rest)""")
old = """        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        if _QRD and T <= 16 and "uk_q8_units" in st:"""
new = """        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        qz = None
        if _QWC and T <= 8:   # v239: qkv on wgemmc into the zero-at-rest fp32 accumulator; the attention reads fp32
            qkv_bf = st["qkvf"][:T * QKV_N].view(T, QKV_N)
            qz = st["qkvf"][:T * QKV_N]
            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0], _QWC_PREW)
        elif _QRD and T <= 16 and "uk_q8_units" in st:"""
s = sub1(s, old, new)
# T > 8 / other branch: qz undefined -> define in the else branch too
old = """    else:
        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        counter = ws0[:nctr].view(torch.int32)
        mom1 = mom2 = mbar = None"""
s = sub1(s, old, old.replace("        mom1 = mom2 = mbar = None", "        mom1 = mom2 = mbar = None\n        qz = None"))
# the o-proj (wgemm, T <= 32) zeroes the qkv accumulator after its wait
old = """            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | (_OPCAP << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))"""
s = sub1(s, old, old.replace("1, _NOZERO[0], (10 if og_", "1, qz if qz is not None else _NOZERO[0], (10 if og_"))
old = """            ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | (_OPCAP << 8) | (_OPS << 16))"""
s = sub1(s, old, old.replace("1, _NOZERO[0], _OPREW", "1, qz if qz is not None else _NOZERO[0], _OPREW"))
# wgemmw (warming variant) must not be used with _QWC (it gets _NOZERO): assert
old = """        if _OWARM and window and T <= _OWARM_MAXT:"""
s = sub1(s, old, """        assert not (_OWARM and qz is not None), "v239: _QWC needs the o-proj to zero the qkv accumulator"
        if _OWARM and window and T <= _OWARM_MAXT:""")
s = sub1(s, "_OPC = int(os.environ.get(\"MUSE_OPC\", \"0\"))",
         "_QWC = 0   # v239: T <= 8 qkv on wgemmc (fp32 split-K accumulator, attention stages from fp32)\n"
         "_QWC_PREW = 10   # its pre-wait weight tiles (it is the layer's first kernel: no wait to overlap)\n"
         "_OPC = int(os.environ.get(\"MUSE_OPC\", \"0\"))")
assert s.count('"muse_layer_v232"') == 1
pass   # CUDA sources unchanged: keep the v232 module names (compile cache)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
