"""v352 = v351 with K2 (sk2) on by default and the kernels it replaces removed (1 MB budget): muse_bf16_proj's mk (the
16 < T <= 32 qkv; fallback now K2, then torch.mm) and wq (the 16 < T <= 32 unpooler; fallback now K2, then the 12-bit
wgemmc). Local H100 ab141 (K2 vs v350): d32 +1.10%, d16 +1.94%.
usage: python dev/build_v352.py sub_v351.py sub_v352.py"""
import ast, sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


# 1. top-level definitions to drop
import os
KEEP_MK = os.environ.get("KEEP_MK") == "1"   # v354: keep mk as the qkv fallback (only wq removed)
drop = {"PJ_SRC", "PJ_CPP", "_proj_mod", "_pj_d9", "_pj_decode_units", "_pj_compress", "_pj_perm_lane_elem", "_pj_records",
        "_pj_mk_order", "_pj_plan_mk", "_pj_plan_mk_linked", "_PJ_CANDS", "_pj_prepare", "_pj_run", "_pj_tune", "_pj_qkv",
        "_uk_wq_stream", "_uk_plan_wq"}
if KEEP_MK:
    drop = {"_uk_wq_stream", "_uk_plan_wq"}
t = ast.parse(s)
lines = s.split("\n")
spans = []
for n in t.body:
    nm = getattr(n, "name", None)
    if nm is None and isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
        nm = n.targets[0].id
    if nm in drop:
        spans.append((n.lineno - 1, n.end_lineno))
found = len(spans)
assert found == len(drop), (found, len(drop))
keep = [True] * len(lines)
for a, b in spans:
    for i in range(a, b):
        keep[i] = False
s = "\n".join(l for l, k in zip(lines, keep) if k)
# 2. build list / prepare
if not KEEP_MK:
    s = rep(s, "(lambda: _moe_mod(32)), _proj_mod) + _moe_pre()", "(lambda: _moe_mod(32))) + _moe_pre()")
    s = rep(s, '    _pj_prepare(st, weights["qkv_gate"])\n', "")
    s = rep(s, '    _pj_tune(st, weights["qkv_gate"])\n', "")
    # 3. qkv dispatch: K2 for 16 < T <= 32, torch.mm when neither rd nor K2 serves the batch
    s = rep(s, """        elif _K2Q and 16 < T <= 32 and st.get("k2"):   # v351: sk2 qkv
            qkv_bf = _k2_run(st, "qkv_gate", data["attn_input"], T, QKV_N, HIDDEN, _K2_PRE["qkv"])
        else:
            _proj_mod().pj_set_carve(_QCARVE)
            _pj_qkv(st, data["attn_input"], qkv_bf)
            _proj_mod().pj_set_carve(-1)""", """        elif _K2Q and 8 < T <= 32 and st.get("k2"):   # v351: sk2 qkv (v352: mk removed)
            qkv_bf = _k2_run(st, "qkv_gate", data["attn_input"], T, QKV_N, HIDDEN, _K2_PRE["qkv"])
        else:   # v352: fallback (weights the rd / sk2 packers refused)
            qkv_bf = torch.mm(data["attn_input"], st["qkv"].t())""")
# 4. UK: the wq kernel family
i0 = s.index('UK_SRC = r"""')
i1 = s.index('"""', i0 + 15)
uk = s[i0:i1]
a = uk.index("\nnamespace wq {")
c = uk.index("// v329: muse_bf16_proj's wqx (m <= 128 unpooler)")
uk = uk[:a] + "\n" + uk[c:]
s = s[:i0] + uk + s[i1:]
s = rep(s, """void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);
""", "")
s = rep(s, 'functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve"]', 'functions=["rd_run", "wqx_run", "uk_set_carve"]')
s = rep(s, """    st["uk_wq_units"] = _uk_wq_stream(_uk_wg_units(cn["units"], 1), KB, 1)
    st["uk_wq_esc"] = _uk_plan_wq(S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
""", "")
s = rep(s, """    if m <= 16:
        _uk_mod().rd_run(st["uk_rd_units"], x, out, st["uk_rd_esc"], st["uk_KB"], st["uk_base"], 2, 2, 4, 1, 1, 49)
    else:
        nt, ws = (32, 16) if m <= 32 else (128, 12)   # same packing / escape plan (NWG 1, CL 1, KQ 4)
        _uk_mod().wq_run(st["uk_wq_units"], x, out, st["uk_wq_esc"], st["uk_KB"], st["uk_base"], nt, 1, 1, ws, 8, st["uk_dbg"],
                         (1 << 16) | (4 << 20) | (1 << 24))""", """    assert m <= 16, "v352: rd unpooler only (wq removed)"
    _uk_mod().rd_run(st["uk_rd_units"], x, out, st["uk_rd_esc"], st["uk_KB"], st["uk_base"], 2, 2, 4, 1, 1, 49)""")
s = rep(s, """    elif T <= GEMV_MAX_T and (_UKUNP & (1 if T <= 16 else 2)) and "uk_rd_units" in st:""",
        """    elif T <= 16 and (_UKUNP & 1) and "uk_rd_units" in st:   # v352: rd up to 16 tokens (wq removed)""")
s = rep(s, """    elif T <= 128 and (_UKUNP & 4) and "uk_wq_units" in st:
        f = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        _uk_unp(st, moe, f)
""", "")
# 5. K2 on by default
for k in ("_K2Q", "_K2O", "_K2U"):
    s = rep(s, '%s = int(os.environ.get("MUSE_%s", "0"))' % (k, k[1:]), '%s = int(os.environ.get("MUSE_%s", "1"))' % (k, k[1:]))
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
