"""Slim, name-prefixed copy of the attention entry embedded in alygg77's public decode layer (Apache-2.0; their work on
vjeux's base, github.com/vjeux/okc-2026). Keeps ATT7_CUDA_SRC (comments / indentation stripped: same code) + its C++
declaration and the Python launcher (_att7 build, workspaces, plans, _launch7). Patches: buffer guards dropped (plain
tensors, pre-allocated by the layer before capture), _launch7 writes into a caller-provided `out`, optional early
PDL trigger (-DOKC_A7EARLY=1: launch_dependents right after each griddepcontrol.wait), own extension name.
Every module-level name gets the prefix _A7_.
usage: python dev/ext_att_slim.py SRC OUT"""
import ast, io, re, sys, tokenize
sys.path.insert(0, __import__("os").path.dirname(__file__))
from cstrip import strip_c   # noqa: E402

SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()
lines = s.split("\n")
tree = ast.parse(s)
KEEP = ["ATT7_CUDA_SRC", "ATT7_CPP_SRC", "_ATT7", "_att7", "_WS7", "_NUM_SMS7", "_workspace7", "_num_sms7", "_TUNED7",
        "OKC_FLATCOOP", "OKC_PDL", "OKC_FLAT1B", "OKC_PLAIN8", "OKC_F2", "OKC_S2", "OKC_W0_L1", "OKC_W0_PR", "OKC_W0_L8",
        "_plan7", "_CL7", "_cluster_bufs7", "_INV_FREQ_CACHE", "_inv_freq", "_launch7", "LOG2E"]
segs = {}
for n in tree.body:
    names = set()
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        names = {n.name}
    elif isinstance(n, ast.Assign):
        for t in n.targets:
            if isinstance(t, ast.Name):
                names.add(t.id)
    for nm in names & set(KEEP):
        if nm not in segs:
            seg = lines[n.lineno - 1:n.end_lineno]
            if isinstance(n, ast.FunctionDef) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(
                    getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str) and len(n.body) > 1:
                d = n.body[0]
                a, b = d.lineno - n.lineno, d.end_lineno - n.lineno
                seg = seg[:a] + seg[b + 1:]
            segs[nm] = "\n".join(seg)
missing = [k for k in KEEP if k not in segs]
assert not missing, missing
body = "\n\n".join(segs[k] for k in KEEP) + "\n"


def repl_src(body, name):
    m = re.search(r"^" + name + r' = r"""', body, re.M)
    assert m, name
    a = m.end()
    b = body.index('"""', a)
    return body[:a] + "\n" + strip_c(body[a:b]) + body[b:]


body = repl_src(body, "ATT7_CUDA_SRC")
# early PDL trigger option (after every griddepcontrol.wait helper call)
n_w = body.count("pdl_wait();")
assert n_w == 3, n_w
body = body.replace("pdl_wait();", "pdl_wait();\n#if OKC_A7EARLY\npdl_launch_dependents();\n#endif")
# guards dropped
assert body.count("_guarded(t) for t in (") == 2
body = body.replace("_guarded(t) for t in (", "t for t in (")
# caller-provided output
old = "def _launch7(data, dbg=None, _mod=None, pdl=None, **override):"
assert body.count(old) == 1
body = body.replace(old, "def _launch7(data, dbg=None, _mod=None, pdl=None, out=None, **override):")
old = "    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)\n"
assert body.count(old) == 1
body = body.replace(old, "    if out is None:\n        out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)\n")
# own extension name + the early-trigger define from a module flag
old = 'name=f"muse_att_v298w1_{arch}"'
assert body.count(old) == 1
body = body.replace(old, 'name=f"muse_layer_a7_e{int(bool(A7_EARLY))}_{arch}"')
old = 'extra_cuda_cflags=["-DOKC_QDIRECT=0",'
assert body.count(old) == 1
body = body.replace(old, 'extra_cuda_cflags=[f"-DOKC_A7EARLY={int(bool(A7_EARLY))}", "-DOKC_QDIRECT=0",')
body += "\nA7_EARLY = 0\n"
# prefix module-level names
tree2 = ast.parse(body)
names = set()
for node in tree2.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        names.add(node.name)
    elif isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name):
                names.add(t.id)
PFX = "_A7_"
toks = list(tokenize.generate_tokens(io.StringIO(body).readline))
out, depth, prev = [], 0, None
for i, tok in enumerate(toks):
    tt, sv = tok.type, tok.string
    if tt == tokenize.OP and sv in "([{":
        depth += 1
    elif tt == tokenize.OP and sv in ")]}":
        depth -= 1
    if tt == tokenize.NAME and sv in names:
        is_attr = prev is not None and prev.type == tokenize.OP and prev.string == "."
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        is_kw = depth > 0 and nxt is not None and nxt.type == tokenize.OP and nxt.string == "=" and not (
            prev is not None and prev.type == tokenize.OP and prev.string == "[")
        if not is_attr and not is_kw:
            tok = tok._replace(string=PFX + sv)
    if tt == tokenize.COMMENT:
        tok = tok._replace(string="")
    out.append(tok)
    if tt not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
        prev = tok
body2 = tokenize.untokenize(out)
body2 = "\n".join(l.rstrip() for l in body2.split("\n"))
body2 = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", body2)
hdr = ("# ===================================================================================================================\n"
       "# v315: EXTERNAL ATTENTION for decode (q_len 1): the attention entry of alygg77/okc-muse-spark-kernels kernels/\n"
       "# muse_decode_layer.py (commit 6cae49a, Apache License 2.0), their work on vjeux's base (github.com/vjeux/okc-2026,\n"
       "# commit f35a41e, Apache License 2.0). Portions Copyright vjeux; Muse Spark Open Kernel Challenge (OKC) kernels - team\n"
       "# alygg77, Copyright 2026 alygg77. Embedded with comments stripped, buffer guards dropped, names prefixed _A7_.\n"
       "# ===================================================================================================================\n")
res = hdr + body2
compile(res, OUT, "exec")
open(OUT, "w").write(res)
print("wrote", OUT, len(res.encode()), "bytes; renamed", len(names))
