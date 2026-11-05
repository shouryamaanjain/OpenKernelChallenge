"""D1CSC plumbing for a hybrid submission whose embedded D1K source has D1_CSC (dev/d1k.py, Nov 2): prepare() builds the
A path's compressed unit copies (_csc_pack: 35072 B per unit) for D1K when -DD1_CSC is among _D1K_FLAGS and every
expert's scales fit; otherwise D1K runs the same flags without D1_CSC on the uncompressed copies. Both the module and
the weight dict are fixed in prepare (no build or allocation inside the timed calls).
usage: python tools/patch_d1csc.py in.py out.py   (then set the flags with tools/embed_d1k.py ... -DD1_CSC,...)"""
import sys

s = open(sys.argv[1]).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:160])
    s = s.replace(old, new)


rep("""    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)""", """    st = {"own": own, "ext": _X_prepare(weights)}
    # D1K: with -DD1_CSC its units are the A path's compressed copies (falls back to the uncompressed ones if a scale
    # does not fit the nibble window + exception list)
    st["d1kflags"] = tuple(_D1K_FLAGS)
    st["d1kw"] = own
    if "-DD1_CSC" in _D1K_FLAGS:
        packed, okc = {}, True
        for key in ("w1", "w2"):
            parts = []
            for e in range(own[key].shape[0]):
                c, o = _csc_pack(own[key][e])
                parts.append(c)
                okc = okc and o
            packed[key] = torch.stack(parts).contiguous()
        if okc:
            st["d1kw"] = dict(own, w1=packed["w1"], w2=packed["w2"])
        else:
            st["d1kflags"] = tuple(f for f in _D1K_FLAGS if f != "-DD1_CSC")
    _d1k_module(st["d1kflags"])
    st["d1k"] = _d1k_state(own["w1"].device)""")
rep("""        return _d1k_run(_d1k_module(), {"hidden_states": data["hidden_states"].contiguous(),
                                         "topk_ids": data["topk_ids"].contiguous(),
                                         "topk_weights": data["topk_weights"].contiguous(),
                                         "config": data["config"]}, state["own"], state["d1k"], out)""",
    """        return _d1k_run(_d1k_module(state["d1kflags"]), {"hidden_states": data["hidden_states"].contiguous(),
                                                          "topk_ids": data["topk_ids"].contiguous(),
                                                          "topk_weights": data["topk_weights"].contiguous(),
                                                          "config": data["config"]}, state["d1kw"], state["d1k"], out)""")
open(sys.argv[2], "w").write(s)
print("patched ->", sys.argv[2])
