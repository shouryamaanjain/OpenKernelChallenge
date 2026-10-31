"""v292 = v291 + XMOE: above 32 tokens (v16, v32 and nearby T 33..528) the MoE runs on alygg77's public NVFP4 MoE kernel
(alygg77/okc-muse-spark-kernels, Apache-2.0, notices kept; dev/ext_slim.py makes the embedded copy dev/ext/ext_x.py).
The moe session measured its RS-wgmma stream-K W path +8.0% (v16) / +9.5% (v32) faster than the sibling kernel on the
H200 (slower on the H100: the local judge cannot rank it). Inputs are the layer's moeprep outputs (pn rows, ids, wts),
the output goes into the persistent moe rows the unpooler reads. Knob _XMOE (env MUSE_XMOE, default 1; 0 = sibling).
The external MAIN build compiles in a prepare() thread beside ours; its weight copies (5 layouts) are packed after.
usage: python dev/build_v292.py   (reads sub_v291.py + dev/ext/ext_x.py, writes sub_v292.py)"""
SRC, OUT = "sub_v291.py", "sub_v292.py"
s = open(SRC).read()
ext = open("dev/ext/ext_x.py").read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


# knob
rep("_MPDRY32 = 0   #", "_XMOE = int(os.environ.get(\"MUSE_XMOE\", \"1\"))   # v292: T > 32 MoE on alygg77's public kernel (0: the sibling)\n_MPDRY32 = 0   #")
# prepare: start the external MAIN compile beside our builds, pack its weights after the join
rep("""def prepare(weights):
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    ths, errs = _build_start()
""", """def _x_weights(weights):   # v292: the layer's expert weights under the external kernel's names
    return {"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"], "w2": weights["w2"],
            "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"], "post_norm_w": weights["post_expert_norm"]}


def _x_sfx(weights):   # v292: the external kernel's PRMT scale decode is exact only for positive normal e4m3 scales
    prmt = _X_PRMT_SCALES and _X__scales_prmt_exact(weights["w13_sf"][:LOCAL_EXPERTS], weights["w2_sf"][:LOCAL_EXPERTS])
    return ("-DOKC_PRMTSC=1",) if prmt else ()


def prepare(weights):
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    ths, errs = _build_start()
    if _XMOE:   # v292: the external MAIN build compiles beside ours
        import threading as _thx
        _xs = _x_sfx(weights)

        def _xrun():
            try:
                _X__ext(tuple(_X__main_defines(_xs)) + _xs)
            except BaseException as e:
                errs.append(e)
        ths.append(_thx.Thread(target=_xrun))
        ths[-1].start()
""")
rep("    _build_join(ths, errs)\n", "    _build_join(ths, errs)\n    if _XMOE:   # v292: external kernel's weight copies (its build is cached by now)\n        st[\"xmoe\"] = _X_prepare(_x_weights(weights))\n")
# kernel_fn: T > 32 branch
old = """        hy = _MOEH > 0 and T <= 256
        if hy:   # hybrid: moe8 takes the experts with at most _MOEH tokens (-> moeA), the moe session's kernel the rest"""
new = """        hy = _MOEH > 0 and T <= 256 and not (_XMOE and "xmoe" in st)
        if _XMOE and "xmoe" in st:   # v292: alygg77's public kernel (RS-wgmma stream-K W path), CHUNK_TOKENS per launch
            xs = st["xmoe"]
            xe = _X__ext(tuple(_X__main_defines(xs["sfx"])) + xs["sfx"])
            xe.okc_set_pdl(1 if _X_PDL else 0)   # (host-side launch mode, read at each launch: a variant can switch it)
            for m0 in range(0, T, _X_CHUNK_TOKENS):
                m1 = min(T, m0 + _X_CHUNK_TOKENS)
                xe.okc_run(xs["w"], xs["scratch"], pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"],
                           xs["grid"])
        elif hy:   # hybrid: moe8 takes the experts with at most _MOEH tokens (-> moeA), the moe session's kernel the rest"""
rep(old, new)
old2 = """        _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24),
                               pr, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])"""
assert s.count(old2) == 1
i = s.index(old2)
# the sibling call (and the hy moe8 part above it) only when the external kernel is not used
blk_start = s.index(new) + len(new)
seg = s[blk_start:i + len(old2)]
seg_ind = "\n".join(("    " + l if l.strip() else l) for l in seg.split("\n"))
s = s[:blk_start] + seg_ind.replace("\n            " + "_moe_mod(_moe_bk(T))", "\n        if not (_XMOE and \"xmoe\" in st):\n            _moe_mod(_moe_bk(T))", 1) + s[i + len(old2):]
# append the external module
s = s.rstrip("\n") + "\n\n\n# ===================================================================================================================\n" \
    "# v292: EXTERNAL MoE KERNEL for T > 32 (alygg77/okc-muse-spark-kernels kernels/muse_moe_w4a16.py, Apache License 2.0).\n" \
    "# Its license / attribution notices follow verbatim (its first line, the okc tag of its own problem, is kept as a comment).\n" \
    "# ===================================================================================================================\n" \
    + ext.replace("# okc: problem=muse_moe_w4a16", "# (original first line) okc: problem=muse_moe_w4a16", 1) + "\n_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))\n"
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
