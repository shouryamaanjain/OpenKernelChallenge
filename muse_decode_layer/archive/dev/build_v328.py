"""v328 = v326 + PDLKV2 in the external decode attention (A7): on non-flat, non-warp-specialized, non-SPEC, non-ONE
launches with PDL (MODE 1 / 3: decode sliding at B >= 2), each CTA waits for its page-table indices, issues the K/V
gathers of its first STAGES - 1 tiles (stages 0 .. STAGES - 2; the quantized query lives in stage STAGES - 1) and the
next index loads BEFORE griddepcontrol.wait, i.e. while the qkv GEMV still streams (it leaves DRAM headroom at
T 16 / 32). Rows of the current tokens (pos >= seq) are not gathered (issue_kv(.., false)); the existing post-wait
patch fills them from the new k / v. After the wait: q loads, then cp_wait<0> (the pre-issued groups are older), and
the post-wait first-tiles loop is skipped. d16 s: 2 tiles per CTA = the whole window prefetched; d32 s: 2 of 4.
Knob _A7_PDLKV (MUSE_A7PDLKV, default 1) -> -DOKC_PDLKV2 (module keyed by it).
usage: python dev/build_v328.py   (reads sub_v326.py, writes sub_v328.py)"""
SRC, OUT = "sub_v326.py", "sub_v328.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("#define OKC_PDLKV 0\n", "#define OKC_PDLKV 0\n#ifndef OKC_PDLKV2\n#define OKC_PDLKV2 1\n#endif\n")
rep("{\nif constexpr (!WS) {\n#pragma unroll\nfor (int y = 0; y < STAGES - 1; ++y) issue_idx(y);\n}\ncp_commit();\n",
    "{\nconst bool pdlkv = (OKC_PDLKV2 & 1) && !WS && !Cfg<L, FLAT>::S2 && !ONE && ((MODE & 8) == 0 || (OKC_PDLKV2 & 2)) && p.pdlf;\n"
    "if constexpr (!WS) {\n#pragma unroll\nfor (int y = 0; y < STAGES - 1; ++y) issue_idx(y);\n}\ncp_commit();\n"
    "if constexpr (!WS && !Cfg<L, FLAT>::S2) {\n"
    "if (pdlkv) {\n"
    "cp_wait<0>();\n"
    "csync<WS, NT>();\n"
    "#pragma unroll\n"
    "for (int k = 0; k < STAGES - 1; ++k) {\n"
    "if (k < ntiles) issue_kv(k, false);\n"
    "issue_idx(k + STAGES - 1);\n"
    "cp_commit();\n"
    "}\n"
    "}\n"
    "}\n")
rep("cp_wait<IDXF ? 1 : 0>();\ncsync<WS, NT>();",
    "if (pdlkv) cp_wait<0>();\nelse cp_wait<IDXF ? 1 : 0>();\ncsync<WS, NT>();")
rep("if (!one) {\n#pragma unroll\nfor (int k = 0; k < STAGES - 1; ++k) {\nif (k < PRE && k < ntiles) issue_kv(k, false);",
    "if (!one && !pdlkv) {\n#pragma unroll\nfor (int k = 0; k < STAGES - 1; ++k) {\nif (k < PRE && k < ntiles) issue_kv(k, false);")
# Python: module keyed by (early, pdlkv)
rep("def _A7__att7(early=None):\n", "def _A7__att7(early=None, kv=None):\n")
rep("""    e = int(bool(_A7_A7_EARLY if early is None else early))
    if e not in _A7__ATT7:""", """    e = int(bool(_A7_A7_EARLY if early is None else early))
    kv = int(_A7_PDLKV if kv is None else kv)
    if (e, kv) not in _A7__ATT7:""")
rep("""        _A7__ATT7[e] = load_inline(name=f"muse_layer_a7_e{e}_{arch}", cpp_sources=_A7_ATT7_CPP_SRC, cuda_sources=_A7_ATT7_CUDA_SRC,
                            functions=["run"], extra_cuda_cflags=[f"-DOKC_A7EARLY={e}", """,
    """        _A7__ATT7[(e, kv)] = load_inline(name=f"muse_layer_a7_e{e}_k{kv}_{arch}", cpp_sources=_A7_ATT7_CPP_SRC, cuda_sources=_A7_ATT7_CUDA_SRC,
                            functions=["run"], extra_cuda_cflags=[f"-DOKC_A7EARLY={e}", f"-DOKC_PDLKV2={kv}", """)
rep("    return _A7__ATT7[e]\n", "    return _A7__ATT7[(e, kv)]\n")
rep("_A7__ATT7 = {}\n", "_A7__ATT7 = {}\n_A7_PDLKV = int(os.environ.get(\"MUSE_A7PDLKV\", \"1\"))   # v328: pre-wait K/V gathers (0: v327)\n")

# per-launch opt-out (tma bit 17, set from Python for batches below _A7_PDLKV_MINB): run() marks p.pdlf = 2, launch()
# then clears it -> the kernel takes the v327 prologue
rep("const bool pdl = ((tma >> 16) & 1) && major >= 9;\n",
    "const bool pdl = ((tma >> 16) & 1) && major >= 9;\np.pdlf = ((tma >> 17) & 1) ? 2 : 0;\n")
rep("Params p = p0;\np.pdlf = pdl ? 1 : 0;\n", "Params p = p0;\np.pdlf = (pdl && p0.pdlf != 2) ? 1 : 0;\n")
rep("    tma = int(plan.get(\"tma\", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)\n",
    "    tma = int(plan.get(\"tma\", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16) | ((1 << 17) if B < _A7_PDLKV_MINB else 0)\n")
rep("_A7_PDLKV = int(os.environ.get(\"MUSE_A7PDLKV\", \"1\"))   # v328: pre-wait K/V gathers (0: v327)\n",
    "_A7_PDLKV = int(os.environ.get(\"MUSE_A7PDLKV\", \"1\"))   # v328: pre-wait K/V gathers (0: v327)\n_A7_PDLKV_MINB = int(os.environ.get(\"MUSE_A7PDLKV_MINB\", \"2\"))   # v328: smallest batch with them\n")

# stage-count knob for the non-flat A7 kernels (OKC_STN; module keyed by it): more stages = more tiles gathered pre-wait
rep("#define OKC_STN 3\n", "#ifndef OKC_STN\n#define OKC_STN 3\n#endif\n")
rep("""    kv = int(_A7_PDLKV if kv is None else kv)
    if (e, kv) not in _A7__ATT7:""", """    kv = int(_A7_PDLKV if kv is None else kv)
    kv = kv if _A7_STN == 3 else (kv, _A7_STN)
    if (e, kv) not in _A7__ATT7:""")
rep("""        _A7__ATT7[(e, kv)] = load_inline(name=f"muse_layer_a7_e{e}_k{kv}_{arch}", cpp_sources=_A7_ATT7_CPP_SRC, cuda_sources=_A7_ATT7_CUDA_SRC,
                            functions=["run"], extra_cuda_cflags=[f"-DOKC_A7EARLY={e}", f"-DOKC_PDLKV2={kv}", """,
    """        kv0, stn = (kv, 3) if isinstance(kv, int) else kv
        _A7__ATT7[(e, kv)] = load_inline(name=f"muse_layer_a7_e{e}_k{kv0}" + (f"_s{stn}" if stn != 3 else "") + f"_{arch}", cpp_sources=_A7_ATT7_CPP_SRC, cuda_sources=_A7_ATT7_CUDA_SRC,
                            functions=["run"], extra_cuda_cflags=[f"-DOKC_A7EARLY={e}", f"-DOKC_PDLKV2={kv0}", f"-DOKC_STN={stn}", """)
rep("_A7_PDLKV_MINB = int(", "_A7_STN = int(os.environ.get(\"MUSE_A7STN\", \"3\"))   # v328: non-flat stage count\n_A7_PDLKV_MINB = int(")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
