"""Build a combination candidate from a validated base (sub_v296-style hybrid): apply the patch tools a set of W-path
defines needs, append the defines to _X_MAIN_DEFINES, append D1K flags to _D1K_FLAGS (the D1K patch is applied when
a D1K flag needs it), and add the hashed extension name for long define tuples. Writes out.py and compiles it.
usage: python tools/mkcombo.py base.py out.py [W:-DOKC_AXDEF=1 ...] [M:-DOKC_X=1 ...] [S:-DOKC_Y=1 ...] [D:-DD1_PERM=1 ...]
  W: both W-path builds (MAIN, bs 33-384, and W32, bs 17-32); M: the MAIN build only (filtered out of W32's tuple);
  S: the W32 build only (appended to _X_W32_EXTRA)
  W flags handled: OKC_AXDEF (patch_axdef), OKC_DMASK (patch_dmask), OKC_WBREP (patch_wbrep), OKC_MS1X4 (patch_ms1x4),
  OKC_RWARM (patch_rwarm), OKC_GLW (patch_glw, needs OKC_EARLYW), OKC_EARLYW / OKC_XL2 (already in the source).
  D flags: any -DD1_* (patch_d1pair adds D1_PAIR / PAIRSEQ / NSTAT / BPIPE; D1_PERM / DEPTH / ... exist already)."""
import os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base, out = sys.argv[1], sys.argv[2]
wflags = [a[2:] for a in sys.argv[3:] if a.startswith("W:")]
mflags = [a[2:] for a in sys.argv[3:] if a.startswith("M:")]
sflags = [a[2:] for a in sys.argv[3:] if a.startswith("S:")]
dflags = [a[2:] for a in sys.argv[3:] if a.startswith("D:")]
PATCH = {"OKC_AXDEF": "patch_axdef.py", "OKC_DMASK": "patch_dmask.py", "OKC_WBREP": "patch_wbrep.py",
         "OKC_MS1X4": "patch_ms1x4.py", "OKC_RWARM": "patch_rwarm.py", "OKC_GLW": "patch_glw.py"}
D1PATCH_KEYS = ("D1_PAIR", "D1_PAIRSEQ", "D1_NSTAT", "D1_BPIPE")
tmp = out + ".tmp.py"
src = open(base).read()
open(tmp, "w").write(src)


def run_patch(tool):
    global src
    nxt = tmp + ".n.py"
    r = subprocess.run(["python3", os.path.join(ROOT, "tools", tool), tmp, nxt], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    os.replace(nxt, tmp)
    src = open(tmp).read()


for f in wflags + mflags + sflags:
    name = f.split("=")[0].replace("-D", "")
    if name in PATCH and ("#ifndef " + name) not in src:
        run_patch(PATCH[name])
if any(k in f for f in dflags for k in D1PATCH_KEYS) and "D1_NSTAT" not in src:
    run_patch("patch_d1pair.py")
# W defines
m = re.search(r'^_X_MAIN_DEFINES = \((.*)\)$', src, re.M)
assert m, "_X_MAIN_DEFINES"
items = [x.strip() for x in m.group(1).split(",") if x.strip()]
for f in wflags:
    q = '"' + f + '"'
    key = f.split("=")[0]
    items = [x for x in items if not x.strip('"').startswith(key + "=")] + [q]
for f in mflags:
    q = '"' + f + '"'
    key = f.split("=")[0]
    items = [x for x in items if not x.strip('"').startswith(key + "=")] + [q]
src = src[:m.start()] + "_X_MAIN_DEFINES = (" + ", ".join(items) + ")" + src[m.end():]
if mflags:  # MAIN-only defines: listed in _X_MAIN_ONLY and filtered out of both W32 tuple constructions
    assert "_X_MAIN_ONLY" not in src, "base already has MAIN-only defines"
    mo = "_X_MAIN_ONLY = (" + ", ".join('"' + f + '"' for f in mflags) + ",)\n"
    a = src.index("_X_W32_EXTRA = (")
    src = src[:a] + mo + src[a:]
    old_w = "tuple(_X__main_defines(state[\"sfx\"])) + tuple(_X_W32_EXTRA)"
    assert src.count(old_w) == 1, old_w
    src = src.replace(old_w, "tuple(d for d in _X__main_defines(state[\"sfx\"]) if d not in _X_MAIN_ONLY) + tuple(_X_W32_EXTRA)")
    old_k = "_X__ext(tuple(_X__main_defines(sfx)) + tuple(_X_W32_EXTRA) + sfx)"
    assert src.count(old_k) == 1, old_k
    src = src.replace(old_k, "_X__ext(tuple(d for d in _X__main_defines(sfx) if d not in _X_MAIN_ONLY) + tuple(_X_W32_EXTRA) + sfx)")
if sflags:  # W32-only defines
    m2 = re.search(r"^_X_W32_EXTRA = \((.*)\)$", src, re.M)
    assert m2, "_X_W32_EXTRA"
    it2 = [x.strip() for x in m2.group(1).split(",") if x.strip()]
    for f in sflags:
        key = f.split("=")[0]
        it2 = [x for x in it2 if not x.strip("'\"").startswith(key + "=")] + ["'" + f + "'"]
    src = src[:m2.start()] + "_X_W32_EXTRA = (" + ", ".join(it2) + ")" + src[m2.end():]
# D1K flags
m = re.search(r"^_D1K_FLAGS = \[(.*)\]$", src, re.M)
assert m, "_D1K_FLAGS"
ditems = [x.strip() for x in m.group(1).split(",") if x.strip()]
for f in dflags:
    key = f.split("=")[0]
    ditems = [x for x in ditems if not x.strip("'").split("=")[0] == key] + ["'" + f + "'"]
src = src[:m.start()] + "_D1K_FLAGS = [" + ", ".join(ditems) + "]" + src[m.end():]
# hashed extension name for long define tuples
old = '''        tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
'''
new = '''        tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
        if len(tag) > 140:  # (long define tuples: a hashed tail keeps the extension name importable)
            import hashlib
            tag = tag[:100] + "_h" + hashlib.md5(tag.encode()).hexdigest()[:12]
'''
if "hashlib.md5(tag.encode())" not in src:
    assert src.count(old) == 1
    src = src.replace(old, new)
open(out, "w").write(src)
os.remove(tmp)
compile(src, out, "exec")
print("wrote", out, "| W:", " ".join(wflags) or "-", "| M:", " ".join(mflags) or "-", "| S:", " ".join(sflags) or "-",
      "| D:", " ".join(dflags) or "-")
