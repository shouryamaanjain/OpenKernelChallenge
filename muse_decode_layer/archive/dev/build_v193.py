"""v193 = v192 + "early pooler" knobs for T <= 8 (overlap the pooler's weight stream with the o-proj and boundary):
  _OPC     o-proj GEMV on the 12-bit compressed wgemmc (st["o_c"]; 12.6 MB instead of 16.8, smaller shared memory)
  _OPS     o-proj wgemmc ring stages code (prew bits 16-17: 0 = 10 stages, 1 = 8, 2 = 6)
  _PSS     pooler wgemmc ring stages code (same encoding)
  _BND4_ET boundary #1 (bnd4) triggers its dependents at entry (disc bit 16) instead of after its PDL wait, so the
           pooler launches while the o-proj still runs and prefetches its weights through the o-proj / boundary phases
           (it needs the o-proj's and the pooler's CTAs to fit one SM together: TN 8 with o-proj 6 + pooler 8 stages =
           ~212 KB of shared memory).
python build_v193.py base out tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


# ---- bnd4: optional trigger at entry (disc bit 16); the zeroing modes keep their meaning in disc & 15
k0 = s.index("__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256) bnd4_kernel(")
k1 = s.index("__global__", k0 + 10)
body = s[k0:k1]


def rb(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:160])
    body = body.replace(old, new)


rb("""    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rank = cl_rank();
""", """    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (disc & 16) PDL_TRIGGER();   // early trigger: the next GEMV launches (and prefetches its weights) right away
    const int rank = cl_rank();
""")
rb("    PDL_WAIT(); PDL_TRIGGER();\n    const bool hb = e < nb;\n", "    PDL_WAIT(); if (!(disc & 16)) PDL_TRIGGER();\n    const bool hb = e < nb;\n")
rb("    } else if (disc == 1 && hb && (tid & 3) == 0) {", "    } else if ((disc & 15) == 1 && hb && (tid & 3) == 0) {")
rb("    } else if (disc == 2 && hb) {", "    } else if ((disc & 15) == 2 && hb) {")
s = s[:k0] + body + s[k1:]

# ---- wgemmc: ring-depth variants (prew bits 16-17: 0 = 10 stages, 1 = 8, 2 = 6); the kernel reads only bits 0-15
rep("""    if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""",
    """    const int ssel = (int)((prew >> 16) & 3);   // ring depth variant (T <= 8 only): 0 = 10 stages, 1 = 8, 2 = 6
    if (TN == 8 && ssel == 1) wgemmc_launch<8, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 8 && ssel == 2) wgemmc_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""")

# ---- prepare: the o-proj in the 12-bit format too
rep("""        "unp_c": _ct_compress(weights["unpooler"].contiguous()),
""", """        "unp_c": _ct_compress(weights["unpooler"].contiguous()),
        "o_c": _ct_compress(weights["o"].contiguous()),
""")

# ---- kernel_fn: o-proj on wgemmc for T <= 8 (knob), stage variants, bnd4 early trigger, pooler stages
rep("""        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | (_OPCAP << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))""",
    """        elif _OPC and T <= 8:   # 12-bit o-proj (v193): smaller ring, so the early-launched pooler fits beside it
            ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | (_OPCAP << 8) | (_OPS << 16))
        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | (_OPCAP << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))""")
rep("""        ext.bnd4(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 2)""",
    """        ext.bnd4(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 2 | (16 if (_BND4_ET and T <= 8) else 0))""")
rep("""        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW | (_PCAP << 8))""",
    """        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],
                   (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_PCAP << 8) | ((_PSS if T <= 8 else 0) << 16))""")
rep("""_PREW = int(os.environ.get("MUSE_PREW", "4"))""", """_PREW = int(os.environ.get("MUSE_PREW", "4"))
_OPC = int(os.environ.get("MUSE_OPC", "1"))   # T <= 8: o-proj on the 12-bit wgemmc (v193)
_OPS = int(os.environ.get("MUSE_OPS", "2"))   # T <= 8 o-proj ring: 0 = 10 stages, 1 = 8, 2 = 6
_PSS = int(os.environ.get("MUSE_PSS", "1"))   # T <= 8 pooler ring: 0 = 10 stages, 1 = 8, 2 = 6
_BND4_ET = int(os.environ.get("MUSE_BND4_ET", "1"))   # T <= 8: boundary #1 triggers the pooler at entry (early pooler)
_PREW_E = int(os.environ.get("MUSE_PREW_E", "8"))   # pooler pre-wait stages when it launches early""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
