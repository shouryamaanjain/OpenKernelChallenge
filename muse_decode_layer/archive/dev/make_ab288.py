"""H200 self-A/B probe builder on dev/make_ab_layer.py's self mode, patched for:
  - variants with "_AB_PIN": 1 use a state copy whose cuBLASLt picks are re-tuned with the search off (pinned only),
  - a time budget relative to prepare()'s start (the judge's 300 s limit, AB_PREP_LIMIT default 262 s),
  - the W-heavy loads first (verify 16 / 32, decode 32, then decode 16, verify 1, decode 1),
  - optional extra MoE builds compiled in prepare's parallel phase (_MOEX_PRE),
  - the cuBLASLt search budget (0 = search off in the probe).
usage: python dev/make_ab288.py SRC OUT REPS LT_BUDGET 'A_SELF_DICT' 'EXTRA_LIST' 'MOEX_PRE_TUPLE'
e.g.   python dev/make_ab288.py sub_v290.py sub_ab102.py 24 0 '{"_MOEX": 0}' '[("Bk", {"_KVW": set()}), ("Ap", {"_MOEX": 0, "_KVW": set()})]' '(0,)'"""
import re, subprocess, sys

SRC, OUT, REPS, LTB, SELF, EXTRA, PRE = sys.argv[1:8]
subprocess.run([sys.executable, "dev/make_ab_layer.py", SRC, SRC, OUT, REPS, EXTRA, "--self", SELF], check=True)
s = open(OUT).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep("\ndef prepare(weights):\n", "\n_AB_PIN = 0\n_PREP_T0 = [0.0]\n\n\ndef prepare(weights):\n    import time as _tm0\n    _PREP_T0[0] = _tm0.time()\n")
rep("""    dev = "cuda"
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1.0)
    gen = torch.Generator(device=dev).manual_seed(4321)""",
    """    dev = "cuda"
    _st_pin = None
    if any(isinstance(v_[2], dict) and v_[2].get("_AB_PIN") for v_ in _AB_VARIANTS(A)):
        _st_pin = dict(st)
        _old_s = globals()["_LT_SEARCH"]
        globals()["_LT_SEARCH"] = 0
        _lt_tune(_st_pin, dev)
        globals()["_LT_SEARCH"] = _old_s
        print(f"AB pinned picks re-tuned ({time.time() - _PREP_T0[0]:.0f} s into prepare)", flush=True)
    print(f"AB probe starts {time.time() - _PREP_T0[0]:.0f} s into prepare", flush=True)
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1.0)
    gen = torch.Generator(device=dev).manual_seed(4321)""")
rep("""                fn = (lambda d, m=vmod: m.kernel_fn(d, _ab_stA(st))) if vmod is not None else (lambda d: kernel_fn(d, st))""",
    """                fn = (lambda d, m=vmod: m.kernel_fn(d, _ab_stA(st))) if vmod is not None else (
                    (lambda d: kernel_fn(d, _st_pin)) if (isinstance(vset, dict) and vset.get("_AB_PIN")) else (lambda d: kernel_fn(d, st)))""")
rep("""        if time.time() - t_start > 170:   # prepare() limit 300 s: stop before the probe could push past it""",
    """        if time.time() - _PREP_T0[0] > float(os.environ.get("AB_PREP_LIMIT", "262")):   # prepare() limit 300 s""")
rep("""    shapes = [("decode 1", 1, 1), ("decode 16", 16, 1), ("decode 32", 32, 1),
              ("verify 1", 1, 8), ("verify 16", 16, 8), ("verify 32", 32, 8)]""",
    """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]""")
m = re.search(r"^_MOEX_PRE = .*$", s, re.M)
assert m, "no _MOEX_PRE"
s = s[:m.start()] + f"_MOEX_PRE = {PRE}   # ab: extra MoE builds for the variants" + s[m.end():]
if float(LTB) > 0:
    rep('_LT_BUDGET = float(os.environ.get("MUSE_LT_BUDGET", "90"))', f'_LT_BUDGET = float(os.environ.get("MUSE_LT_BUDGET", "{LTB}"))')
else:
    if '_LT_SEARCH = int(os.environ.get("MUSE_LT_SEARCH", "0"))' not in s:
        rep('_LT_SEARCH = int(os.environ.get("MUSE_LT_SEARCH", "1"))', '_LT_SEARCH = int(os.environ.get("MUSE_LT_SEARCH", "0"))')
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
