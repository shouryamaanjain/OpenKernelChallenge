"""v315 = v310 + alygg77's public decode attention (their work on vjeux's base; Apache-2.0, notices kept) for q_len 1:
dev/ext_att_slim.py -> dev/ext/ext_a7.py (stripped, prefixed _A7_). Knob _A7 (env MUSE_A7): bit 0 decode sliding, bit 1
decode full (default 3); _A7_A7_EARLY (env MUSE_A7E, default 1): launch_dependents right after the qkv wait (our
attention's _A_LTRIG 2 equivalent, so the o-proj prefetches its weights during the attention). Its workspaces are
allocated in prepare (none during capture); it writes the gated output straight into our og rows.
usage: python dev/build_v315.py [SRC OUT]"""
import sys
SRC, OUT = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("sub_v310.py", "sub_v315.py")
s = open(SRC).read()
a7 = open("dev/ext/ext_a7.py").read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("\ndef prepare(weights):\n", "\n" + a7 + "\n_A7 = int(os.environ.get(\"MUSE_A7\", \"3\"))   # v315: bit 0 decode sliding, bit 1 decode full on the external attention\n"
    "_A7_A7_EARLY = int(os.environ.get(\"MUSE_A7E\", \"1\"))   # v315: its early PDL trigger (the o-proj prefetches during the attention)\n"
    "_A7_MINB = int(os.environ.get(\"MUSE_A7_MINB\", \"1\"))   # v315: smallest batch on the external attention\n\n\n"
    "def prepare(weights):\n")
# precompile beside our builds
rep("(_load, _attn_mod, _moe_mod,", "(_load, _attn_mod, _A7__att7, _moe_mod,")
# workspaces before any capture (their launcher only reallocates when a call needs more)
rep("    _build_join(ths, errs)\n", """    _build_join(ths, errs)
    if _A7:   # v315: the external attention's workspaces (q_len 1: B * nc * 16 rows <= 512 * 8 * 16) and cluster buffers
        _A7__workspace7(512 * 8 * 16, dev)
        _A7__cluster_bufs7(1, 1, dev)
        _A7__inv_freq(500000.0, dev)
        _A7__inv_freq(0.0, dev)
""")
# the call site: q_len 1 on the external attention when its bit is set
rep("""    _attn_mod().attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],""",
    """    if _A7 and L == 1 and (_A7 & (1 if window else 2)) and _A7_MINB <= B <= 512:   # v315: alygg77's decode attention
        _A7__launch7({"config": cfg, "qkv": qkv_bf, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
                      "k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
                      "k_scale": data["k_scale"], "v_scale": data["v_scale"]}, pdl=True, out=og.view(B, L, og.shape[1]))
    else:
     _attn_mod().attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
