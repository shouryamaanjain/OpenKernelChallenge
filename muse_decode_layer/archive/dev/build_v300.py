"""v300 = v299 + XLFIN: the external MoE kernel's grid barrier + final pass replaced by okc_fin, a small PDL combine
kernel (dev/ext_lfin.py patch, regenerated dev/ext/ext_x.py): the kernel writes its route -> ybuf row table (S.pos)
after routing and exits after phase B; okc_fin waits for it, sums w * rsqrt(mean(ybuf^2) + 1e-8) * ybuf per token into
the moe rows and zeroes the per-call counters (doneA / xready / doneAs / ctr[0..1]) the final section zeroed.
Runtime switch (one build): a 5th scratch tensor turns it on. Knob _XLFIN (env MUSE_XLFIN, default 1).
usage: python dev/build_v300.py   (reads sub_v299.py + dev/ext/ext_x.py, writes sub_v300.py)"""
SRC, OUT = "sub_v299.py", "sub_v300.py"
s = open(SRC).read()
ext = open("dev/ext/ext_x.py").read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


# replace the embedded external section with the regenerated one
mk = "\n\n\n# ===================================================================================================================\n# v292: EXTERNAL MoE KERNEL for T > 32"
i = s.index(mk)
s = s[:i] + mk + s[i + len(mk):].split("\n", 1)[0] + "\n" if False else s[:i]
s = s.rstrip("\n") + "\n\n\n# ===================================================================================================================\n" \
    "# v292: EXTERNAL MoE KERNEL for T > 32 (alygg77/okc-muse-spark-kernels kernels/muse_moe_w4a16.py, Apache License 2.0).\n" \
    "# Its license / attribution notices follow verbatim (its first line, the okc tag of its own problem, is kept as a comment).\n" \
    "# ===================================================================================================================\n" \
    + ext.replace("# okc: problem=muse_moe_w4a16", "# (original first line) okc: problem=muse_moe_w4a16", 1) + "\n_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))\n"
assert s.count("def _X_prepare(") == 1 and s.count("okc_fin") >= 2
# knob + call
rep("_XMOE_MINT = int(", "_XLFIN = int(os.environ.get(\"MUSE_XLFIN\", \"1\"))   # v300: external MoE final pass on okc_fin (PDL combine kernel)\n_XMOE_MINT = int(")
rep('''    xe.okc_set_pdl(1 if _X_PDL else 0)   # (host-side launch mode, read at each launch: a variant can switch it)
    for m0 in range(0, T, _X_CHUNK_TOKENS):
        m1 = min(T, m0 + _X_CHUNK_TOKENS)
        xe.okc_run(xs["w"], xs["scratch"], pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"], xs["grid"])''',
'''    xe.okc_set_pdl(1 if _X_PDL else 0)   # (host-side launch mode, read at each launch: a variant can switch it)
    scr = xs["scratch"] + [xs["dbg0"], xs["posg"]] if _XLFIN else xs["scratch"]   # v300: 5 tensors = LFIN on
    for m0 in range(0, T, _X_CHUNK_TOKENS):
        m1 = min(T, m0 + _X_CHUNK_TOKENS)
        xe.okc_run(xs["w"], scr, pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"], xs["grid"])
        if _XLFIN:
            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0)''')
rep('''        st["xmoe"] = _X_prepare(_x_weights(weights))
''', '''        st["xmoe"] = _X_prepare(_x_weights(weights))
        st["xmoe"]["posg"] = torch.full((_X_CHUNK_TOKENS * 8,), -1, dtype=torch.int32, device=dev)   # v300: route -> ybuf row
        st["xmoe"]["dbg0"] = torch.zeros(0, dtype=torch.int64, device=dev)
''')
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
