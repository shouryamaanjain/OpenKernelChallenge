"""v388 = v384 + QWQ (knob _QWQ = min T, default 17): 16 < T <= 32 qkv on muse_bf16_proj's 12-bit wq kernel in 3-CTA
K-split clusters (their H200 pick for m = 32: NT 32, NWG 1, CL 3, WS 16, XS 16, DP 1, KQ 4) instead of mk.
usage: python dev/build_v388.py SRC(v384) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep("#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4)",
    "#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4) X(32, 1, 3, 16, 16, 1, 4)")
rep("""        st[f"uk_q{b}_esc"] = _uk_plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR).to(dev)
    st["uk_q_base"], st["uk_q_KB"] = comp["base"], KB""", """        st[f"uk_q{b}_esc"] = _uk_plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR).to(dev)
    st["uk_q_base"], st["uk_q_KB"] = comp["base"], KB
    if _QWQ:
        cn = _uk_compress_nat(w.contiguous())
        assert cn["base"] == comp["base"]
        st["uk_qwq_units"] = _uk_wq_stream(_uk_wg_units(cn["units"], 1), KB, 3)
        st["uk_qwq_esc"] = _uk_plan_wq(S, KB, 1, 3, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
        st["uk_qwq_dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)""")
rep("""            _pj_qkv(st, data["attn_input"], qkv_bf)""", """            if _QWQ and _QWQ <= T <= 32 and "uk_qwq_units" in st:
                _uk_mod().wq_run(st["uk_qwq_units"], data["attn_input"], qkv_bf, st["uk_qwq_esc"], st["uk_q_KB"], st["uk_q_base"], 32, 1, 3, 16, 16,
                                 st["uk_qwq_dbg"], (1 << 16) | (4 << 20) | (1 << 24))
            else:
                _pj_qkv(st, data["attn_input"], qkv_bf)""")
rep("_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"1\"))   # v384: T = 1 routing + pre-expert norm inside moe8 (no moeprep)\n",
    "_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"1\"))   # v384: T = 1 routing + pre-expert norm inside moe8 (no moeprep)\n"
    "_QWQ = int(os.environ.get(\"MUSE_QWQ\", \"17\"))   # v388: 16 < T <= 32 qkv on wq (3-CTA K-split clusters) from this T\n")
s = s.replace('"muse_layer_v329_uk"', '"muse_layer_v388_uk"')
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
