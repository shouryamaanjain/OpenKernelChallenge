"""v191 = v190 + the qkv GEMV at T <= 16 on muse_bf16_proj's current rd kernel with the VE escape correction (their
src/rd.cu, Oct 27; code bit 23): m <= 8 rd(MT 1, ST 1, WK 16, CS 1, code 229 | VE), 9..16 rd(2, 1, 4, 4, 50275 | VE,
a 4-CTA cluster along K) - their H200 picks (standalone qkv m=1 / 8 / 16: 9.20 / 9.38 / 9.42 us vs our sk18 / sk16 / mk
9.6 / 9.7 / 11.2 in-layer). The uk module's rd moves to that source (RD_NO_LEGACY: only the listed instantiations; the
unpooler keeps RDKC(2, 2, 4, 1, 2, 16), code 49, with its PDL launch); VE records by plan_rd_ve (ESR 16, asserted).
As the layer's first kernel the qkv rd launches without the PDL attribute; its LAYER_TRIGGER (launch_dependents,
right after the weight prologue is issued) lets the attention launch early. Knob _QRD (0 = the sk18 / sk16 / mk path).
python build_v191.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
P = "/home/ubuntu/okc-work/muse_bf16_proj/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v190.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v191.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v191"
s = open(SRC).read()
rd = open(P + "src/rd.cu").read()
sub82 = open(P + "sub_v82.py").read()


def rep(t, old, new, cnt=1):
    assert t.count(old) == cnt, (t.count(old), old[:140])
    return t.replace(old, new)


# ---------------------------------------------------------------- CUDA: their current rd (VE) + the layer's wq
# the unpooler's RDL7 launch (cs == 1) keeps the PDL attribute it had in v150
rd = rep(rd, "    if (cs == 1) { kf<<<strips / rt, wk * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, 0); return; }        \\\n",
         "    if (cs == 1) { cudaLaunchConfig_t l1 = {}; l1.gridDim = dim3((unsigned)(strips / rt)); l1.blockDim = dim3(wk * 32); \\\n"
         "      l1.dynamicSmemBytes = smem; l1.stream = st; cudaLaunchAttribute a1[1];                                          \\\n"
         "      a1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a1[0].val.programmaticStreamSerializationAllowed = 1; \\\n"
         "      l1.attrs = a1; l1.numAttrs = 1; cudaLaunchKernelEx(&l1, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0); return; } \\\n")
rd = rd[:rd.index("\n// router: w = stream-ordered hi/lo units")] + "\n"   # rr_run / rrb_run / rrt_run: not needed
i = s.index('UK_SRC = r"""') + len('UK_SRC = r"""')
j = s.index('"""', i)
old = s[i:j]
k = old.index('TORCH_CHECK(false, "rd: no instantiation')
e = old.index("\n}\n", k) + 3
wq = old[e:]
assert wq.lstrip().startswith("// wq: GEMM on 12-bit compressed BF16 weights"), wq[:80]
assert "#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4)" in old[:2000]
new = """// muse_bf16_proj kernels as the layer's qkv (T <= 16: rd with VE, their src/rd.cu of Oct 27) and unpooler (8 < T <= 32:
// rd code 49 / wq, their Oct 26 wq.cu) GEMVs; hooks = PDL wait / trigger. Only the instantiations the layer uses.
#define LAYER_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define LAYER_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define RD_NO_LEGACY 1
#define RD_ER4 1
#define RD_ESR 16
#define D9_LAYOUT 1
#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) RDX(1, 1, 16, 1, 8, 8388837) RDX(2, 1, 4, 4, 8, 8438883)
#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4)
""" + rd + "\n" + wq
assert '"""' not in new
s = s[:i] + new + s[j:]


# ---------------------------------------------------------------- Python: VE records, qkv packing and dispatch
def grab(src, name):
    a = src.index("\ndef " + name + "(") + 1
    b = a
    while True:   # next top-level statement
        b = src.index("\n", b + 1)
        if b + 1 >= len(src) or (src[b + 1] not in " \n#" and not src.startswith("\n", b + 1)):
            break
    return src[a:b + 1]


ve = grab(sub82, "plan_rd_ve").replace("def plan_rd_ve(", "def _uk_plan_rd_ve(")
QRD = '''

''' + ve + '''

# qkv on rd (T <= 16): (MT, ST, WK, CS, code) per token bucket, their H200 picks with VE (code bit 23)
_QRD_CFG = {8: (1, 1, 16, 1, 229 | (1 << 23)), 16: (2, 1, 4, 4, 50275 | (1 << 23))}


def _uk_prepare_qkv(st, w):
    """qkv_gate [2304, 8192] in rd's 12-bit perm units (stream order per (WK, CS)) with VE escape records (ESR 16)."""
    dev = w.device
    comp = _uk_compress_bf16(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    for b, (MT, ST, WK, CS, code) in _QRD_CFG.items():
        assert (code >> 23) & 1 and not (code >> 27) & 1, "qkv rd: VE codes only (bit 27 is not lossless)"
        WR = 1 << ((code >> 11) & 3)
        KU = KB // CS // WK
        assert KU * CS * WK == KB and S % WR == 0
        st[f"uk_q{b}_units"] = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
        st[f"uk_q{b}_esc"] = _uk_plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR).to(dev)   # asserts <= 16 escapes per warp
    st["uk_q_base"], st["uk_q_KB"] = comp["base"], KB


def _uk_qkv(st, x, out):
    T = x.shape[0]
    b = 8 if T <= 8 else 16
    MT, ST, WK, CS, code = _QRD_CFG[b]
    _uk_mod().rd_run(st[f"uk_q{b}_units"], x, out, st[f"uk_q{b}_esc"], st["uk_q_KB"], st["uk_q_base"], MT, ST, WK, CS, 1, code)


def _uk_prepare('''
s = rep(s, "\n\ndef _uk_prepare(", QRD)
# build the uk module whenever either user is on; prepare the qkv units
s = rep(s, "((_uk_mod,) if _UKUNP else ())", "((_uk_mod,) if (_UKUNP or _QRD) else ())")
s = rep(s, """    if _UKUNP:
        _uk_prepare(st, weights["unpooler"])
""", """    if _UKUNP:
        _uk_prepare(st, weights["unpooler"])
    if _QRD:
        _uk_prepare_qkv(st, weights["qkv_gate"])
""")
s = rep(s, """        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        _pj_qkv(st, data["attn_input"], qkv_bf)
""", """        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        if _QRD and T <= 16 and "uk_q8_units" in st:
            _uk_qkv(st, data["attn_input"], qkv_bf)
        else:
            _pj_qkv(st, data["attn_input"], qkv_bf)
""")
s = rep(s, "_UKUNP = 3   #", "_QRD = int(os.environ.get(\"MUSE_QRD\", \"1\"))   # T <= 16: the qkv GEMV on muse_bf16_proj's rd with VE (0: sk18 / sk16 / mk)\n_UKUNP = 3   #")
s = re.sub(r'"muse_layer_v\d+[a-z0-9]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
