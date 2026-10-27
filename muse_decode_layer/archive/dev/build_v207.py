"""v207 = base + fail-safe preparation of the proj session's packers (robustness on held-out weights): _uk_prepare
(unpooler rd / wq) and _uk_prepare_qkv (qkv rd with VE) assert per-warp escape-record capacities (16 / 32; ~1e-14 odds
per warp for randn / sqrt(K) weights). If one raises, the keys it added are dropped and kernel_fn takes the fallback
paths it already has (unpooler: wgemmc / cuBLAS, qkv: the pj kernels). python build_v207.py base out tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("""    if _UKUNP:
        _uk_prepare(st, weights["unpooler"])
    if _QRD:
        _uk_prepare_qkv(st, weights["qkv_gate"])
""", """    if _UKUNP:
        _safe_prep(_uk_prepare, st, weights["unpooler"])
    if _QRD:
        _safe_prep(_uk_prepare_qkv, st, weights["qkv_gate"])
""")
rep("""def _uk_prepare_qkv(st, w):""", """def _safe_prep(fn, st, w):
    \"\"\"run a packer; if it fails (e.g. an escape-record capacity on unusual weights), drop what it added so that
    kernel_fn's `key in st` checks route to the fallback kernels\"\"\"
    before = set(st)
    try:
        fn(st, w)
    except Exception as e:   # noqa: BLE001 -- any packer failure has the same fallback
        for k in set(st) - before:
            del st[k]
        print(f"prepare: {fn.__name__} failed ({type(e).__name__}: {str(e)[:120]}); using the fallback kernels", flush=True)


def _uk_prepare_qkv(st, w):""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
