"""Build a hybrid submission: our kernel for bs <= THRESH, an external Apache-2.0 kernel file for larger batches.
The external file's module-level names get a prefix (tokenize-based: NAME tokens that are module-level definitions,
not attribute accesses, not imports, not keyword-argument names), its own TINY/TINY2/MID variants are disabled (only
its MAIN build is compiled), and its prepare / kernel_fn are called from ours. Its license notice is kept verbatim.

usage: python tools/mkhybrid.py ours.py ext.py out.py [THRESH] [HI]
(HI: batches above HI tokens run our full build again -- the external kernel launches in 384-token chunks, so above
that it streams the weights once per chunk; our build takes up to 1024 tokens in one launch)"""
import ast, io, sys, tokenize

ours_p, ext_p, out_p = sys.argv[1:4]
THRESH = int(sys.argv[4]) if len(sys.argv) > 4 else 32
HI = int(sys.argv[5]) if len(sys.argv) > 5 else 0
PFX = "_X_"
ext = open(ext_p).read()
tree = ast.parse(ext)
names, imported = set(), set()
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        names.add(node.name)
    elif isinstance(node, ast.Assign):
        for t in node.targets:
            for n in ast.walk(t):
                if isinstance(n, ast.Name):
                    names.add(n.id)
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        if isinstance(node.target, ast.Name):
            names.add(node.target.id)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        for a in node.names:
            imported.add((a.asname or a.name).split(".")[0])
names -= imported
names -= {"__doc__"}
# keyword-argument names used anywhere (f(name=...)) and function parameter names must not be renamed at those sites;
# we only skip NAME tokens directly followed by '=' inside a call's parentheses (tracked by paren depth)
toks = list(tokenize.generate_tokens(io.StringIO(ext).readline))
out = []
depth = 0
prev = None
for i, tok in enumerate(toks):
    tt, s = tok.type, tok.string
    if tt == tokenize.OP and s in "([{":
        depth += 1
    elif tt == tokenize.OP and s in ")]}":
        depth -= 1
    if tt == tokenize.NAME and s in names:
        is_attr = prev is not None and prev.type == tokenize.OP and prev.string == "."
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        is_kw = depth > 0 and nxt is not None and nxt.type == tokenize.OP and nxt.string == "=" and not (
            prev is not None and prev.type == tokenize.OP and prev.string in ("[",))
        if not is_attr and not is_kw:
            tok = tok._replace(string=PFX + s)
    out.append(tok)
    if tt not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
        prev = tok
ext2 = tokenize.untokenize(out)
# only the MAIN build of the external kernel (bs > THRESH never reaches TINY / TINY2 / MID)
for nm in ("TINY_DEFINES", "TINY2_DEFINES", "MID_DEFINES"):
    key = PFX + nm + " = ("
    assert key in ext2, nm
# (overridden at the very end of the file: the external code itself extends these tuples further down)
ext2 += ("\n\n# hybrid: only the external MAIN build is used (bs > threshold): its smaller variants are not compiled\n"
         + PFX + "TINY_DEFINES = ()\n" + PFX + "TINY2_DEFINES = ()\n" + PFX + "MID_DEFINES = ()\n")
compile(ext2, "ext2", "exec")

ours = open(ours_p).read()
assert "\ndef prepare(" in ours and "\ndef kernel_fn(" in ours
ours = ours.replace("\ndef prepare(", "\ndef _own_prepare(", 1).replace("\ndef kernel_fn(", "\ndef _own_kernel_fn(", 1)
# our full build (bs > 32) is only used above HI: otherwise do not compile it
_a = "    _module()\n    for th in ths:\n        th.join()\n    for m in (1, 32, 0):\n"
_a8 = "    _module()\n    for th in ths:\n        th.join()\n    for m in (1, 8, 32, 0):\n"
assert ours.count(_a) + ours.count(_a8) == 1, "prepare build list changed"
if not HI:
    ours = ours.replace(_a, "    for th in ths:\n        th.join()\n    for m in (1, 32):\n", 1)
    ours = ours.replace(_a8, "    for th in ths:\n        th.join()\n    for m in (1, 8, 32):\n", 1)
glue = f'''

# ===================================================================================================================
# Hybrid dispatch. Batches of at most {THRESH} tokens run the kernel above (ours); larger batches run the external
# kernel below (its RS-wgmma stream-K path is faster on the H200 for W-heavy routings). The external code is used under
# the Apache License 2.0 with its notices retained; its module-level names carry the prefix {PFX} so the two coexist.
# ===================================================================================================================
_HYB_THRESH = {THRESH}
_HYB_HI = {HI}  # above this many tokens: our full build again (0: never)


def prepare(weights):
    # the external MAIN build compiles in a background thread while our weights are repacked and our builds compile
    import threading
    lo, cnt = {PFX}LOCAL_START, {PFX}LOCAL_EXPERTS
    prmt = {PFX}PRMT_SCALES and {PFX}_scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    # (CSC chains: their prepare adds these defines when the compressed copies fit -- precompile that build)
    if prmt and globals().get("{PFX}XCSC", False) and globals().get("{PFX}XCSC_SFX", True):
        sfx = sfx + ("-DOKC_CSC=1",)
        if globals().get("{PFX}XCSC5_SFX", False):
            sfx = sfx + ("-DOKC_CSC5=1",)
    th = threading.Thread(target=lambda: {PFX}_ext(tuple({PFX}_main_defines(sfx)) + sfx), daemon=True)
    th.start()
    own = _own_prepare(weights)
    th.join()
    return {{"own": own, "ext": {PFX}prepare(weights)}}


def kernel_fn(data, state):
    M = data["hidden_states"].shape[0]
    if M <= _HYB_THRESH or (_HYB_HI and M > _HYB_HI):
        return _own_kernel_fn(data, state["own"])
    return {PFX}kernel_fn(data, state["ext"])
'''
hdr = ("# Hybrid submission. Portions (below the marker 'EXTERNAL KERNEL') are from alygg77/okc-muse-spark-kernels\n"
       "# (Apache License 2.0, which itself retains portions Copyright vjeux, https://github.com/vjeux/okc-2026);\n"
       "# their notices are reproduced verbatim at the start of that section.\n")
first, rest = ours.split("\n", 1)
assert first.startswith("# okc: problem="), first
res = first + "\n" + hdr + rest + glue + "\n\n# ============================== EXTERNAL KERNEL (Apache-2.0, notices below) ==============================\n" + ext2
# the external file's own top-level 'from typing import TypedDict' etc. are harmless repeats
compile(res, out_p, "exec")
open(out_p, "w").write(res)
print(f"wrote {out_p}: {len(res)} bytes; renamed {len(names)} external module-level names; threshold {THRESH}, hi {HI}")
