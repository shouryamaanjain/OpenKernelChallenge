"""v270 / v272 = base + pg2 (dev/g270/pg2.py: own TMA + wgmma BF16 GEMM) as an option for the T > 32 projection GEMMs,
and (v272) pgb: the o-proj / unpooler GEMM fused with the following residual boundary (bnd5), knob _PGB.
Knob _PG (env MUSE_PG, default 0 = the pinned cuBLASLt configs): bitmask over (gemm, T) in _PG_BITS. A pg2 GEMM is
launched with the PDL attribute (its first weight stages load before griddepcontrol.wait), its producer triggers
griddepcontrol.launch_dependents after its last load, and LB = 2 configs leave registers / shared memory for a
co-resident CTA of the next kernel (bnd5 / moeprep / attention), whose pre-wait work then overlaps the GEMM.
The pg module compiles with the others in _build_start() when _PG_BUILD (default 1).
usage: python build_v270.py base.py out.py [version]   (cfg table: CFG below)"""
import re, sys
sys.path.insert(0, "/home/ubuntu/okc-work/muse_decode_layer/dev/g270")
import pg, pg2

BASE, OUT = sys.argv[1:3]
VER = sys.argv[3] if len(sys.argv) > 3 else "v270"
s = open(BASE).read()
mv = re.search(r'"muse_layer_(v\d+)"', s).group(1)
s = s.replace(f"muse_layer_{mv}", f"muse_layer_{VER}")

# (gemm, T) -> (NW, S, MC, RED, LB, smem budget KB)
CFG = {
    ("qkv", 128): (72, 4, 1, 1, 2, 128),
    ("o", 128): (64, 1, 1, 0, 2, 128),
    ("pr", 128): (72, 2, 1, 1, 2, 128),
    ("unp", 128): (64, 1, 1, 0, 2, 128),
    ("qkv", 256): (72, 4, 1, 1, 2, 160),
    ("o", 256): (64, 1, 1, 0, 2, 160),
    ("pr", 256): (72, 2, 1, 1, 2, 160),
    ("unp", 256): (64, 1, 1, 0, 2, 160),
}
if len(sys.argv) > 4:
    CFG.update(eval(sys.argv[4]))
ODT = {"qkv": "bf16", "o": "bf16", "unp": "bf16", "pr": "f32"}
cfg_full = {k: (T_, NW, pg2.stages(T_, NW, RED, BUD * 1024), MC, RED, LB, ODT[k[0]]) for k, (NW, S, MC, RED, LB, BUD) in CFG.items()
            for T_ in [k[1]]}
cfgs = sorted(set(cfg_full.values()))
BND = {128: ("bnd", 128, 64, pg2.stages_bnd(128, 64), 2), 256: ("bnd", 256, 64, pg2.stages_bnd(256, 64), 1)}
cfgs = cfgs + [BND[128], BND[256]]
src, cpp, fns = pg2.make_src(cfgs)
src = "\n".join(l for l in src.split("\n") if not re.match(r"\s*//", l))
pg_sel = {k: (pg2.cfg_name(cfg_full[k]), CFG[k][1]) for k in CFG}
pgb_sel = {T_: pg2.cfg_name(c) for T_, c in BND.items()}

block = r'''

# ---- pg2: own TMA + wgmma BF16 GEMM for the T > 32 projections (dev/g270/pg2.py), PDL hooks; off by default
PG_SRC = r"""__PG_SRC__"""
PG_CPP = """__PG_CPP__"""
PG_FNS = __PG_FNS__
_PG = int(os.environ.get("MUSE_PG", "0"))   # bitmask: _PG_BITS[(gemm, T)] -> pg2 instead of the pinned cuBLASLt config
_PG_BUILD = int(os.environ.get("MUSE_PG_BUILD", "1"))
_PG_BITS = {("qkv", 128): 1, ("o", 128): 2, ("pr", 128): 4, ("unp", 128): 8,
            ("qkv", 256): 16, ("o", 256): 32, ("pr", 256): 64, ("unp", 256): 128}
_PG_SEL = __PG_SEL__   # (gemm, T) -> (pg2 instantiation, K splits)
_PGB = int(os.environ.get("MUSE_PGB", "0"))   # bit 0 / 1: o-proj / unpooler + bnd5 fused (pgb) at T = 128; bit 2 / 3: at T = 256
_PGB_SEL = __PGB_SEL__
_PG_CARVE = int(os.environ.get("MUSE_PG_CARVE", "-1"))   # shared-memory carveout preference of pg2 / pgb launches (-1: driver)
_pg = None


def _pg_mod():
    global _pg
    if _pg is None:
        _pg = load_inline("muse_layer___VER___pg", cpp_sources=PG_CPP, cuda_sources=PG_SRC, functions=PG_FNS,
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"]
                          + (["-DPG_WATCHDOG"] if os.environ.get("MUSE_PG_WD") else []), verbose=False)
    return _pg


def _pg_build():
    """background build: a pg2 compile failure leaves the pinned cuBLASLt path in place (never fails prepare())"""
    global _PG
    try:
        _pg_mod()
    except Exception as e:
        print("pg2 build failed, pinned cuBLASLt kept:", repr(e)[-300:], flush=True)
        _PG = 0


def _pg_prep(st, dev):
    """pg2 split-K workspace (fp32 partials) and per-(gemm, T) monotonic tile counters (never reset); pgb moment buffers
    ([2 parities][16 groups][256 tokens][4], each call zeroes the other parity) and grid-barrier counters per site"""
    if not (_PG_BUILD or _PG or _PGB):
        return
    st["pg_ws"] = torch.zeros(12 << 20, dtype=torch.uint8, device=dev).view(torch.float32)
    st["pg_cnt"] = torch.zeros(8 * 256, dtype=torch.int32, device=dev)
    for i, k in enumerate(_PG_BITS):
        st["pg_cnt_" + k[0] + str(k[1])] = st["pg_cnt"][i * 256:(i + 1) * 256]
    for site in ("o128", "unp128", "o256", "unp256"):
        st["pgb_mom_" + site] = torch.zeros(2 * 16 * 256 * 4, dtype=torch.float32, device=dev)
        st["pgb_cnt_" + site] = torch.zeros(4, dtype=torch.int32, device=dev)


def _pgb_on(st, site, T):
    bit = {("o", 128): 1, ("unp", 128): 2, ("o", 256): 4, ("unp", 256): 8}.get((site, T), 0)
    return bool(_PGB & bit) and _pg is not None and "pgb_mom_o128" in st


def _pgb_run(st, site, x, s, alpha, beta, gnext, gb, s_out, h_out, zb):
    """fused GEMM (W = o / unpooler) + residual boundary: s_out / h_out from x and the stream s (bnd5 semantics)"""
    T = x.shape[0]
    _pg.pg_set_carve(_PG_CARVE)
    w = st[_LT_W[site]]
    r = getattr(_pg, _PGB_SEL[T])(x, w, s, alpha, beta, gnext, gb, s_out, h_out, st["pgb_mom_" + site + str(T)],
                                   st["pgb_cnt_" + site + str(T)], zb, 1e-8, 1e-5, 1)
    assert r == 0, f"pgb {_PGB_SEL[T]}: launch status {r}"


def _pg_gemm(st, name, x, out):
    if _pg is None or "pg_ws" not in st:
        return None
    fn, S = _PG_SEL[(name, x.shape[0])]
    _pg.pg_set_carve(_PG_CARVE)
    r = getattr(_pg, fn)(x, st[_LT_W[name]], out, st["pg_ws"], st["pg_cnt_" + name + str(x.shape[0])], S, 1)
    if r != 0:   # nothing was launched: the pinned path runs instead
        print(f"pg2 {fn}: launch status {r}, pinned cuBLASLt used", flush=True)
        return None
    return out

'''
block = (block.replace("__PG_SRC__", src).replace("__PG_CPP__", cpp).replace("__PG_FNS__", repr(fns))
         .replace("__PG_SEL__", repr(pg_sel)).replace("__PGB_SEL__", repr(pgb_sel)).replace("__VER__", VER))
i = s.index("\n\ndef _gemm(st, name, x, out):")
s = s[:i] + block + s[i:]
old = '''    ch = st["lt"].get((name, x.shape[0]))
    w = st[_LT_W[name]]
    if ch is None:'''
assert s.count(old) == 1
s = s.replace(old, '''    if _PG & _PG_BITS.get((name, x.shape[0]), 0) and st.get("pg_on", True) and _pg_gemm(st, name, x, out) is not None:
        return out
    ch = st["lt"].get((name, x.shape[0]))
    w = st[_LT_W[name]]
    if ch is None:''')
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _pg_prep(st, dev)\n    _lt_tune(st, dev)\n    return st\n")
# _lt_tune times the cuBLASLt candidates even when _PG routes those GEMMs to pg2
old = "def _lt_tune(st, dev):\n"
assert s.count(old) == 1
s = s.replace(old, "def _lt_tune(st, dev):\n    st[\"pg_on\"] = False\n    try:\n        _lt_tune0(st, dev)\n    finally:\n        st[\"pg_on\"] = True\n\n\ndef _lt_tune0(st, dev):\n")
old = "((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) if _MOE8 else ())]"
assert s.count(old) == 1
s = s.replace(old, "((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) if _MOE8 else ()) + ((_pg_build,) if (_PG_BUILD or _PG or _PGB) else ())]")
# o-proj + first boundary
old = """    else:
        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["o"]))

    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
"""
assert s.count(old) == 1
s = s.replace(old, """    elif _pgb_on(st, "o", T):
        a = None   # o-proj + bnd5 fused below
    else:
        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["o"]))

    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
""")
old = """    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the o-proj GEMM
"""
assert s.count(old) == 1
s = s.replace(old, """    elif a is None:
        _pgb_run(st, "o", og, data["stream"], st["a1"], st["b1"], st["g_preffn"], st["nozb"][:0], s1, h, st["nozb"][:0])
    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the o-proj GEMM
""")
# unpooler + second boundary
old = """    else:
        f = _gemm(st, "unp", moe, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["unp"]))
    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
"""
assert s.count(old) == 1
s = s.replace(old, """    elif _pgb_on(st, "unp", T):
        f = None   # unpooler + bnd5 fused below
    else:
        f = _gemm(st, "unp", moe, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["unp"]))
    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
""")
old = """    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the unpooler GEMM
"""
assert s.count(old) == 1
s = s.replace(old, """    elif f is None:
        _pgb_run(st, "unp", moe, s1, st["a2"], st["b2"], st["g_next"], st["g_postffn"], s2, hid, ws0)
    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the unpooler GEMM
""")
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "cfgs", [pg2.cfg_name(c) for c in cfgs])
