"""v351 = v350 + K2: keell0renz's sk2 12-bit row-owner GEMVs (public, Apache-2.0: keell0renz/muse-open-kernel-challenge,
bf16_proj kernels on vjeux / alygg77 / chenwainuo bases) for 8 < T <= 32: qkv (_K2Q, T 17..32), o-proj (_K2O),
unpooler (_K2U); bf16 outputs (the attention / bnd4 read bf16). Sources lifted from xk_layer.py with the bfp prefix
renamed _k2; one extra extension module (muse_layer_v351_k2).
usage: python dev/build_v351.py sub_v350.py xk_layer.py sub_v351.py"""
import ast, sys
SRC, XK, OUT = sys.argv[1:4]
s = open(SRC).read()
xk = open(XK).read()
xt = ast.parse(xk)
xl = xk.split("\n")
want = ["bfp__SK2_DELAY", "bfp_CUDA_SRC", "bfp_MBAR_HELPERS", "bfp_WG_HELPERS", "bfp_MAP_SRC", "bfp_SK2_SRC",
        "bfp_SK2_CONFIGS", "bfp_SK2_PICK", "bfp_SK2_K", "bfp__sk2_name", "bfp__sk2_tokr", "bfp__sk2_geom", "bfp__sk2_src",
        "bfp_sk2_tileunits", "bfp_sk2_compress", "bfp_sk2_stream", "bfp_sk2_table", "bfp_fused_pooler_router"]
got = {}
for n in xt.body:
    nm = getattr(n, "name", None)
    if nm is None and isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
        nm = n.targets[0].id
    if nm in want and nm not in got:   # first definition (later redefinitions are wrappers)
        got[nm] = "\n".join(xl[n.lineno - 1:n.end_lineno])
missing = [w for w in want if w not in got]
assert not missing, missing
code = "\n\n".join(got[w] for w in want)
code = code.replace("bfp__", "_k2__").replace("bfp_", "_k2_")
REN = {"_k2_CUDA_SRC": "K2_CUDA_SRC", "_k2_MBAR_HELPERS": "K2_MBAR_SRC", "_k2_WG_HELPERS": "K2_WGH_SRC",
       "_k2_MAP_SRC": "K2_MAP_SRC", "_k2_SK2_SRC": "K2_SK2_SRC"}   # NAME_SRC = r""" -> release2 strips their comments
for a, b in REN.items():
    code = code.replace(a, b)
HDR = '''

# ===================================================================================================================
# v351: EXTERNAL sk2 GEMVs (m <= 32, 12-bit lossless weights, mma.sync, TMA x tiles, row-owner CTAs) from
# keell0renz/muse-open-kernel-challenge kernels/muse_decode_layer.py (Apache License 2.0), Copyright 2026 team keell0renz
# (Bohdan Agarkov); their bf16_proj code builds on vjeux/okc-2026 (commit f35a41e; Portions Copyright vjeux, licensed under
# the Apache License 2.0), alygg77/okc-muse-spark-kernels (commit 6cae49a; submitted by alygg77 under the Apache License
# 2.0 with this notice retained) and chenwainuo/okc (Apache-2.0). Names prefixed _k2; sources otherwise as published.
# ===================================================================================================================
'''
TAIL = r'''

_K2_CPP = """
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
void sk2f(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr, torch::Tensor ptab,
          int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M, int64_t tokr);
void sk2_set_pdl(int64_t n);
"""
_K2_EXT = [None]


def _k2_mod():   # v351: the sk2 extension (common helpers + tensor maps + the picked sk2 configs only)
    if _K2_EXT[0] is None:
        common = K2_CUDA_SRC.replace("@@MBAR@@", K2_MBAR_SRC).replace("@@BODY@@", K2_WGH_SRC)
        _K2_EXT[0] = load_inline(name="muse_layer_v351_k2", cpp_sources="#include <torch/extension.h>\n" + _K2_CPP,
                                 cuda_sources=common + K2_MAP_SRC + _k2__sk2_src(True),
                                 functions=["sk2", "sk2f", "sk2_set_pdl"],
                                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                                 no_implicit_headers=True, verbose=False)
    return _K2_EXT[0]


def _k2_prepare(weights, dev):   # v351: 12-bit streams + escape tables for the picked configs of the enabled roles
    layers = (("qkv_gate",) if _K2Q else ()) + (("o",) if _K2O else ()) + (("unpooler",) if _K2U else ())
    out, comps, shared = {}, {}, {}
    for ci, cfg in enumerate(_k2_SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        if layer not in layers or name not in _k2_SK2_PICK.values():
            continue
        comp = comps.get(layer)
        if comp is None:
            comp = comps[layer] = _k2_sk2_compress(weights[layer].contiguous())
        if comp is None:
            return {}
        lkey = (layer, n_rows, R, NT, NWR, WSK, UPW)
        if lkey not in shared:
            shared[lkey] = (_k2_sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW),) + tuple(_k2_sk2_table(comp, n_rows, R))
        stream, tab, pmax = shared[lkey]
        out[name] = (ci, stream, tab, pmax, comp["base4"], n_rows)
    out["dummy"] = torch.zeros(8, dtype=torch.int64, device=dev)
    return out


def _k2_run(st, layer, x, T, n, k, pre):   # v351: one sk2 GEMV, bf16 [T, n]; pre = weight stages issued before the PDL wait
    ci, stream, tab, pmax, b4, n_rows = st["k2"][_k2__sk2_name(layer, T)]
    out = torch.empty((T, n), dtype=torch.bfloat16, device=x.device)
    e = _k2_mod()
    e.sk2_set_pdl((1 << 30) | pre)
    e.sk2(stream, x, out, tab, pmax, b4, T, n, k, ci, _k2__sk2_tokr(T), 0, st["k2"]["dummy"])
    return out
'''
anchor = "\n# ===================================================================================================================\n# v315: EXTERNAL ATTENTION"
assert s.count(anchor) == 1
s = s.replace(anchor, HDR + code + TAIL + anchor)


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


# knobs
s = rep(s, """_OPCM = int(os.environ.get("MUSE_OPCM", "0"))""", """_K2Q = int(os.environ.get("MUSE_K2Q", "0"))   # v351: sk2 qkv for 16 < T <= 32
_K2O = int(os.environ.get("MUSE_K2O", "0"))   # v351: sk2 o-proj for 8 < T <= 32
_K2U = int(os.environ.get("MUSE_K2U", "0"))   # v351: sk2 unpooler for 8 < T <= 32
_K2_PRE = {"qkv": 2, "o": 15, "un": 15}   # v351: sk2 weight stages before the PDL wait per role
_OPCM = int(os.environ.get("MUSE_OPCM", "0"))""")
# build in prepare's parallel phase, streams after the weights exist
s = rep(s, "for f in (_load, _attn_mod, _A7__att7, _lv_mod, _moe_mod,", "for f in (_load, _attn_mod, _A7__att7, _lv_mod, _moe_mod,) + ((_k2_mod,) if (_K2Q or _K2O or _K2U) else ()) + (")
s = rep(s, """    if _XMOE and _xok:   # v292: external kernel's weight copies (its build is cached by now)""",
        """    if _K2Q or _K2O or _K2U:   # v351: sk2 streams (its extension built in the parallel phase)
        st["k2"] = _k2_prepare(weights, dev)
    if _XMOE and _xok:   # v292: external kernel's weight copies (its build is cached by now)""")
s = rep(s, """        else:
            _proj_mod().pj_set_carve(_QCARVE)
            _pj_qkv(st, data["attn_input"], qkv_bf)
            _proj_mod().pj_set_carve(-1)""", """        elif _K2Q and 16 < T <= 32 and st.get("k2"):   # v351: sk2 qkv
            qkv_bf = _k2_run(st, "qkv_gate", data["attn_input"], T, QKV_N, HIDDEN, _K2_PRE["qkv"])
        else:
            _proj_mod().pj_set_carve(_QCARVE)
            _pj_qkv(st, data["attn_input"], qkv_bf)
            _proj_mod().pj_set_carve(-1)""")
s = rep(s, """        elif _OPCM and 8 < T <= 32:   # v349: 12-bit o-proj, 10-stage ring (every weight unit before the PDL wait)""",
        """        elif _K2O and 8 < T <= 32 and st.get("k2"):   # v351: sk2 o-proj (bf16 out; bnd4 reads bf16)
            a = _k2_run(st, "o", og, T, HIDDEN, og.shape[1], _K2_PRE["o"])
        elif _OPCM and 8 < T <= 32:   # v349: 12-bit o-proj, 10-stage ring (every weight unit before the PDL wait)""")
s = rep(s, """    elif _UNPX_MINT <= T <= 128 and (_UKUNP & 8) and "uk_wqx" in st:   # v329: wqx below 33 (knob)""",
        """    elif _K2U and 8 < T <= 32 and st.get("k2"):   # v351: sk2 unpooler (bf16 out)
        f = _k2_run(st, "unpooler", moe, T, HIDDEN, D_EXPERT, _K2_PRE["un"])
    elif _UNPX_MINT <= T <= 128 and (_UKUNP & 8) and "uk_wqx" in st:   # v329: wqx below 33 (knob)""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
