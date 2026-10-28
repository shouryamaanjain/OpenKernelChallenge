"""v270 = v228 + pg2 (dev/g270/pg2.py: own TMA + wgmma BF16 GEMM) as an option for the T > 32 projection GEMMs.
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
src, cpp, fns = pg2.make_src(cfgs)
src = "\n".join(l for l in src.split("\n") if not re.match(r"\s*//", l))
pg_sel = {k: (pg2.cfg_name(cfg_full[k]), CFG[k][1]) for k in CFG}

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
_pg = None


def _pg_mod():
    global _pg
    if _pg is None:
        _pg = load_inline("muse_layer___VER___pg", cpp_sources=PG_CPP, cuda_sources=PG_SRC, functions=PG_FNS,
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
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
    """pg2 split-K workspace (fp32 partials) and per-(gemm, T) monotonic tile counters (never reset)"""
    if not (_PG_BUILD or _PG):
        return
    st["pg_ws"] = torch.zeros(12 << 20, dtype=torch.uint8, device=dev).view(torch.float32)
    st["pg_cnt"] = torch.zeros(8 * 256, dtype=torch.int32, device=dev)
    for i, k in enumerate(_PG_BITS):
        st["pg_cnt_" + k[0] + str(k[1])] = st["pg_cnt"][i * 256:(i + 1) * 256]


def _pg_gemm(st, name, x, out):
    if _pg is None or "pg_ws" not in st:
        return None
    fn, S = _PG_SEL[(name, x.shape[0])]
    r = getattr(_pg, fn)(x, st[_LT_W[name]], out, st["pg_ws"], st["pg_cnt_" + name + str(x.shape[0])], S, 1)
    if r != 0:   # nothing was launched: the pinned path runs instead
        print(f"pg2 {fn}: launch status {r}, pinned cuBLASLt used", flush=True)
        return None
    return out

'''
block = (block.replace("__PG_SRC__", src).replace("__PG_CPP__", cpp).replace("__PG_FNS__", repr(fns))
         .replace("__PG_SEL__", repr(pg_sel)).replace("__VER__", VER))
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
s = s.replace(old, "((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) if _MOE8 else ()) + ((_pg_build,) if (_PG_BUILD or _PG) else ())]")
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "cfgs", [pg2.cfg_name(c) for c in cfgs])
