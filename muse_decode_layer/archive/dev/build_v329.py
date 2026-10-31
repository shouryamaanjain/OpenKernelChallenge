"""v329 = v328 + muse_bf16_proj's wqx (compressed RS-wgmma unpooler for 32 < T <= 128; H200 judge 18.0 us at m = 128 vs
our cuBLASLt pick ~21.8 us in-layer) as _UKUNP bit 8, made room for by removing dead code: boundary_mc (T <= 2 and
not _BND4_SMALL: dead), bnd6 (_BND6 0 in the final; the knob is now inert), cvt_bf16 (never called), PX's unused dg
instantiations and wgmma_ss widths, and unreferenced Python (marlin / pack_experts / _X_kernel_fn / attention split
helpers). wqx comes from muse_bf16_proj/sub_v106.py (our sibling session's code), config (WS 4, XS 3, S 2, ABL
134610944) = the H200 tuner's pick there.
usage: python dev/build_v329.py   (reads sub_v328.py + ../muse_bf16_proj/sub_v106.py, writes sub_v329.py)"""
import ast, re
SRC, PROJ, OUT = "sub_v328.py", "../muse_bf16_proj/sub_v106.py", "sub_v329.py"
s = open(SRC).read()
pj = open(PROJ).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


def cut_braced(start_pat, within=None):
    """remove from the line holding start_pat through the matching closing brace line (C function / kernel)"""
    global s
    i = s.index(start_pat)
    i = s.rfind("\n", 0, i) + 1
    depth, j, started = 0, i, False
    while True:
        c = s[j]
        if c == "{":
            depth += 1; started = True
        elif c == "}":
            depth -= 1
            if started and depth == 0:
                k = s.index("\n", j) + 1
                s = s[:i] + s[k:]
                return
        j += 1


# ---- (1) dead CUDA in the main module ----
cut_braced("__global__ void __launch_bounds__(256) boundary_mc_kernel(")
cut_braced("void boundary_mc(torch::Tensor b, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,\n")
i = s.index("__global__ void __launch_bounds__(NT) bnd6_kernel(")
t0 = s.rfind("\ntemplate <", 0, i)
assert i - t0 < 200, "bnd6 template line"
s = s[:t0 + 1] + s[i:]
cut_braced("__global__ void __launch_bounds__(NT) bnd6_kernel(")
cut_braced("void bnd6(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,\n")
cut_braced("__global__ void __launch_bounds__(256) cvt_bf16_kernel(")
cut_braced("void cvt_bf16(torch::Tensor in, torch::Tensor out) {")
assert "bnd6_kernel" not in s and "boundary_mc_kernel" not in s and "cvt_bf16_kernel" not in s
# CPP declarations (each up to its ';')
for decl in ("void bnd6(torch::Tensor b, torch::Tensor gb, int64_t use_gb,", "void cvt_bf16(torch::Tensor in, torch::Tensor out);",
             "void boundary_mc(torch::Tensor b, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,"):
    i = s.index(decl)
    j = s.index(";", i) + 1
    j = s.index("\n", j) + 1
    s = s[:i] + s[j:]
rep('functions=["wgemmc", "wgemm", "wgemmw", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc", "bnd4", "bnd5", "lts_run", "lts_enum", "lts_expand", "lc_edge", "wgemmz", "bnd4z", "lts_words", "bnd6", "lts_heur"]',
    'functions=["wgemmc", "wgemm", "wgemmw", "moeprep", "boundary1", "boundary2", "bnd4", "bnd5", "lts_run", "lts_enum", "lts_expand", "lc_edge", "wgemmz", "bnd4z", "lts_words", "lts_heur"]')
assert "boundary_mc(" not in s.replace("ext.boundary_mc(", "")
# Python call sites
rep("""    if T <= 2 and not _BND4_SMALL:
        ext.boundary_mc(a, a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, mom1, 1e-8, 1e-5, 0, st["nozb"][:0])
    elif T <= GEMV_MAX_T:""", """    assert _BND4_SMALL   # v329: boundary_mc removed
    if T <= GEMV_MAX_T:""")
rep("""        if _BND6 and T <= _BND6_MAXT:   # v295
            ext.bnd6(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1,
                     _BND6_NT)
        else:
            ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))""",
    """        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))   # v329: bnd6 removed""")
rep("""    if T <= 2 and not _BND4_SMALL:
        ext.boundary_mc(f, st["g_postffn"], s1, st["a2"], st["b2"], st["g_next"], s2, hid, mom2, 1e-8, 1e-5, 1, ws0)
    elif T <= 8 and ucz:""", """    if T <= 8 and ucz:""")
rep("""        if _BND6 and T <= _BND6_MAXT:   # v295
            ext.bnd6(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 0,
                     _BND6_NT)
        else:
            ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)""",
    """        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)   # v329: bnd6 removed""")
assert "ext.bnd6(" not in s and "ext.boundary_mc(" not in s

# ---- (2) PX: only the configs the layer launches ----
a = s.index("PX_SRC = ")
b = s.index('"""', s.index("\n", a) + 1) if False else None
pxa = s.index("PX_SRC = ")
pxb = s.index("\nPX_CPP = ", pxa)
px = s[pxa:pxb]
dg0 = px.index("namespace dg {")
og0 = px.index("namespace og {")


def drop_wgmma(region, keep):
    out = []
    pos = 0
    for mm in re.finditer(r"template <> DEV void wgmma_ss<(\d+)>\(", region):
        if int(mm.group(1)) == keep:
            continue
        st_ = mm.start()
        j = region.index("\n}\n", st_) + 3
        out.append((st_, j))
    for st_, j in reversed(out):
        region = region[:st_] + region[j:]
    return region


px = px[:dg0] + drop_wgmma(px[dg0:og0], 80) + px[og0:]
og0 = px.index("namespace og {")
px = px[:og0] + drop_wgmma(px[og0:], 128)
lines = px.split("\n")
dgl = [k for k, l in enumerate(lines) if re.match(r"\s*(DGL|DGP)\(", l)]
assert dgl and dgl == list(range(dgl[0], dgl[-1] + 1)), dgl
lines[dgl[0]:dgl[-1] + 1] = ["  DGP(128, 80, 4, 7)"]
px = "\n".join(lines)
s = s[:pxa] + px + s[pxb:]
rep('_px = load_inline("muse_layer_v287_px"', '_px = load_inline("muse_layer_v329_px"')

# ---- (3) unreferenced Python ----
t = ast.parse(s)
_ls = s.split("\n")
for node in sorted((n for n in t.body if isinstance(n, ast.FunctionDef) and n.name in ("_marlin_experts", "_marlin_bank",
                    "pack_experts", "_X_kernel_fn", "_attn_split", "_attn_split8h", "_unpermute_quads")),
                   key=lambda n: -n.lineno):
    del _ls[node.lineno - 1:node.end_lineno]
s = "\n".join(_ls)
for name in ("_marlin_experts", "_marlin_bank", "pack_experts", "_X_kernel_fn", "_attn_split", "_attn_split8h", "_unpermute_quads"):
    assert not re.search(r"\b" + name + r"\(", s), name

# ---- (4) wqx ----
a = pj.index("namespace wqx {")
b = pj.index("}  // namespace wqx") + len("}  // namespace wqx")
ra = pj.index("void wqx_run(torch::Tensor w", b)
rb = pj.index("\n}\n", ra) + 3
mid = pj[b:ra]
enc = mid[mid.index("static PFN_cuTensorMapEncodeTiled_v12000 wqx_get_encode()"):]
enc = enc[:enc.index("\n}\n") + 3]
wqx_cu = ("\n#define WQX_LIST(X) X(4, 3, 2, 134610944)\n" + pj[a:b] + "\n\n" + enc + "\n" + pj[ra:rb])
uka = s.index("UK_SRC = ")
ukb = s.index('\n"""\nUK_CPP = ', uka)
s = s[:ukb] + "\n// v329: muse_bf16_proj's wqx (m <= 128 unpooler)\n" + wqx_cu + s[ukb:]
decl = pj[ra:pj.index("{", ra)].rstrip() + ";\n"
rep("void uk_set_carve(int64_t c);\n\"\"\"", decl + "void uk_set_carve(int64_t c);\n\"\"\"")
rep('_uk = load_inline("muse_layer_v232_uk", cpp_sources=UK_CPP, cuda_sources=UK_SRC, functions=["rd_run", "wq_run", "uk_set_carve"],',
    '_uk = load_inline("muse_layer_v329_uk", cpp_sources=UK_CPP, cuda_sources=UK_SRC, functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve"],')
# Python helpers (renamed into the _uk_ family)
pt = ast.parse(pj)
helpers = {}
for node in pt.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("wqg_starts", "wqg_stream", "plan_wqx"):
        helpers[node.name] = ast.get_source_segment(pj, node)
hsrc = "\n\n".join(helpers[k] for k in ("wqg_starts", "wqg_stream", "plan_wqx"))
hsrc = hsrc.replace("def wqg_starts(", "def _uk_wqg_starts(").replace("def wqg_stream(", "def _uk_wqg_stream(")
hsrc = hsrc.replace("def plan_wqx(", "def _uk_plan_wqx(").replace("_nat_lane_elem(", "_uk_nat_lane_elem(")
rep("\n\ndef _uk_unp(st, x, out):\n", "\n\n" + hsrc + "\n\n\ndef _uk_unp(st, x, out):\n")
rep("""    st["uk_out"] = torch.empty((32, HIDDEN), dtype=torch.bfloat16, device=dev)
""", """    st["uk_out"] = torch.empty((32, HIDDEN), dtype=torch.bfloat16, device=dev)
    if _UKUNP & 8:   # v329: wqx (S = 2 K ranks, 2-CTA clusters over row-tile pairs)
        try:   # its escape plan holds <= 32 records per warp: other weights fall back to cuBLASLt (no uk_wqx)
            starts = _uk_wqg_starts(KB, 2, 2, 0)
            st["uk_wqx"] = (_uk_wqg_stream(_uk_wg_units(cn["units"], 2), starts, 2),   # ABL bit 18: chunked W (GW 2)
                            _uk_plan_wqx(S, KB, starts, comp["rows"], comp["cols"], comp["hb"]).to(dev),
                            torch.tensor(starts, dtype=torch.int64))
            st["uk_wqx_dum"] = (torch.zeros(1, dtype=torch.float32, device=dev), torch.zeros(1, dtype=torch.int32, device=dev))
        except AssertionError as e:
            print("wqx off:", e, flush=True)
""")
rep("""    elif T <= 128 and (_UKUNP & 4) and "uk_wq_units" in st:""",
    """    elif T <= 128 and (_UKUNP & 8) and "uk_wqx" in st:   # v329: wqx
        f = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        ust, esc, kbs = st["uk_wqx"]
        _uk_mod().wqx_run(ust, moe, f, esc, st["uk_KB"], st["uk_base"], 4, 3, 2, st["uk_dbg"], 134610944, kbs, *st["uk_wqx_dum"])
    elif T <= 128 and (_UKUNP & 4) and "uk_wq_units" in st:""")
rep('_UKUNP = int(os.environ.get("MUSE_UKUNP", "3"))', '_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))')

# knob: smallest T for wqx (default 33: T <= 32 keeps rd / wq); moved ahead of the T <= 32 UK branch when lowered
rep("""    elif T <= GEMV_MAX_T and (_UKUNP & (1 if T <= 16 else 2)) and "uk_rd_units" in st:""",
    """    elif _UNPX_MINT <= T <= 128 and (_UKUNP & 8) and "uk_wqx" in st:   # v329: wqx below 33 (knob)
        f = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        ust, esc, kbs = st["uk_wqx"]
        _uk_mod().wqx_run(ust, moe, f, esc, st["uk_KB"], st["uk_base"], 4, 3, 2, st["uk_dbg"], 134610944, kbs, *st["uk_wqx_dum"])
    elif T <= GEMV_MAX_T and (_UKUNP & (1 if T <= 16 else 2)) and "uk_rd_units" in st:""")
rep('_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))', '_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))\n_UNPX_MINT = int(os.environ.get("MUSE_UNPX_MINT", "33"))   # v329: smallest T on wqx')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
