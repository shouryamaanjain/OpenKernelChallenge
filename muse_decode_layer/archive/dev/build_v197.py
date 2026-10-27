"""v197 = base (v192) + moe8 pmode at T <= 8 (moe8_src_p8) (dev/make_m8p.py -> dev/moe8_src_p.py): the pooler + router GEMV, the
routing and the experts in one persistent kernel (replaces wgemmc(pooler) + moeprep + moe8). Knobs _M8P (env MUSE_M8P,
default 1), _M8P_NEARLY (MoE stages issued before the consumers' token-row loads, default 2).
python build_v196.py base out tag"""
import re, subprocess, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC, OUT, TAG = sys.argv[1:4]
subprocess.run([sys.executable, D + "dev/build_m8swap.py", SRC, OUT, TAG, "moe8_src_p8"], check=True)
s = open(OUT).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep('cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run"],', 'cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8_run_p", "moe8c_run"],')
rep("""        st["ucss"] = torch.zeros((64,), dtype=torch.float32, device=dev)       # z-mode per-route sums of squares (zero at rest)
""", """        st["ucss"] = torch.zeros((64,), dtype=torch.float32, device=dev)       # z-mode per-route sums of squares (zero at rest)
        st["m8pp"] = torch.zeros((2 * 8 * D_EXPERT,), dtype=torch.float32, device=dev)   # moe8 pmode: pooler accumulators (2 parities x 8 rows)
        st["m8lg"] = torch.zeros((2 * 8 * N_EXPERTS,), dtype=torch.float32, device=dev)  # ... logits accumulators
        st["m8pbar"] = torch.zeros((8,), dtype=torch.int32, device=dev)                  # ... grid counters / generations
        st["m8ps"] = torch.zeros((2 * 8,), dtype=torch.float32, device=dev)              # ... per-token sums of p^2
""")
# T = 1 (pmode): no separate pooler GEMV ...
rep("""    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW | (_PCAP << 8))""",
    """    m8p = bool(_M8P and T <= _M8P_MAXT and _MOE8 and T <= _MOE8_MAXT and _MOEH == 0 and not _MOE8_FUSE2)
    if m8p:
        pass   # v196: the pooler runs inside moe8 (pmode)
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW | (_PCAP << 8))""")
# ... and no moeprep: moe8 pmode routes, normalizes and runs the experts
rep("""        elif True:
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)
          if _MOE8 and T <= _MOE8_MAXT:""", """        elif m8p:
            m8 = _moe8_mod()
            m8.moe8_run_p(ids, wts, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"],
                          *st["pr_c"], h, st["m8pp"], st["m8lg"], st["router_bias"], st["g_preexp"], st["m8pbar"], st["m8ps"], _M8P_NEARLY)
            if not ucz:
                m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"], _NOZERO[0])
        elif True:
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)
          if _MOE8 and T <= _MOE8_MAXT:""")
rep("""_UCZ = int(os.environ.get("MUSE_UCZ", "1"))""", """_M8P = int(os.environ.get("MUSE_M8P", "1"))   # T = 1: pooler + routing + experts in one moe8 kernel (v196)
_M8P_NEARLY = int(os.environ.get("MUSE_M8P_NEARLY", "2"))
_M8P_MAXT = int(os.environ.get("MUSE_M8P_MAXT", "8"))   # pmode for T <= this (v197)   # MoE stages issued before the consumers' token-row loads
_UCZ = int(os.environ.get("MUSE_UCZ", "1"))""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
