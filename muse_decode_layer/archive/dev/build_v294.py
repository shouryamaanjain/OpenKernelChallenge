"""v294 = v293 + _XMOE_MINT: the external (alygg77) MoE kernel also for T in [_XMOE_MINT, 32] (default 33 = off; the
H200 probe tries 17 = d32). One helper (_xmoe_run) for every external call.
usage: python dev/build_v294.py   (reads sub_v293.py, writes sub_v294.py)"""
SRC, OUT = "sub_v293.py", "sub_v294.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep("_XMOE = int(os.environ.get(\"MUSE_XMOE\", \"1\"))   # v292: T > 32 MoE on alygg77's public kernel (0: the sibling)\n",
    "_XMOE = int(os.environ.get(\"MUSE_XMOE\", \"1\"))   # v292: T > 32 MoE on alygg77's public kernel (0: the sibling)\n"
    "_XMOE_MINT = int(os.environ.get(\"MUSE_XMOE_MINT\", \"33\"))   # v294: ... and for T in [_XMOE_MINT, 32] (33: off)\n")
# helper
rep("def _x_weights(weights):", '''def _xmoe_run(st, pn, ids, wts, moe, data, T):   # v294: the external kernel, CHUNK_TOKENS per launch
    xs = st["xmoe"]
    xe = _X__ext(tuple(_X__main_defines(xs["sfx"])) + xs["sfx"])
    xe.okc_set_pdl(1 if _X_PDL else 0)   # (host-side launch mode, read at each launch: a variant can switch it)
    for m0 in range(0, T, _X_CHUNK_TOKENS):
        m1 = min(T, m0 + _X_CHUNK_TOKENS)
        xe.okc_run(xs["w"], xs["scratch"], pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"], xs["grid"])


def _x_weights(weights):''')
rep('''        if _XMOE and "xmoe" in st:   # v292: alygg77's public kernel (RS-wgmma stream-K W path), CHUNK_TOKENS per launch
            xs = st["xmoe"]
            xe = _X__ext(tuple(_X__main_defines(xs["sfx"])) + xs["sfx"])
            xe.okc_set_pdl(1 if _X_PDL else 0)   # (host-side launch mode, read at each launch: a variant can switch it)
            for m0 in range(0, T, _X_CHUNK_TOKENS):
                m1 = min(T, m0 + _X_CHUNK_TOKENS)
                xe.okc_run(xs["w"], xs["scratch"], pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"],
                           xs["grid"])
''', '''        if _XMOE and "xmoe" in st:   # v292: alygg77's public kernel (RS-wgmma stream-K W path)
            _xmoe_run(st, pn, ids, wts, moe, data, T)
''')
old = '''            hy = _MOEH > 0 and T >= _MOEH_T   # hybrid here too: the hot experts on the moe session's W path
            if hy:'''
new = '''            hy = _MOEH > 0 and T >= _MOEH_T and not (_XMOE and "xmoe" in st and T >= _XMOE_MINT)
            if _XMOE and "xmoe" in st and T >= _XMOE_MINT:   # v294: the external kernel below 33 tokens too (probe knob)
                _xmoe_run(st, pn, ids, wts, moe, data, T)
            elif hy:'''
rep(old, new)
old2 = '''                m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moeA, _NOZERO[0], _NOZERO[0], st["mgs2"],
                             st["m8am"], _M8LTRIG)
            _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24),
                               logits, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])
    elif T <= GEMV_MAX_T:'''
new2 = '''                m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moeA, _NOZERO[0], _NOZERO[0], st["mgs2"],
                             st["m8am"], _M8LTRIG)
            if not (_XMOE and "xmoe" in st and T >= _XMOE_MINT):
                _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24),
                               logits, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])
    elif T <= GEMV_MAX_T:'''
rep(old2, new2)
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
