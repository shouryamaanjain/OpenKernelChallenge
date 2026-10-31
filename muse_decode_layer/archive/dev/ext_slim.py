"""Slim, name-prefixed copy of alygg77's public NVFP4 MoE kernel (Apache-2.0) for embedding in the layer file.
Source: alygg77/okc-muse-spark-kernels kernels/muse_moe_w4a16.py (commit 6cae49a, = the moe session's var/ext copy).
Keeps: the license / attribution header verbatim, the MAIN build's CUDA source (comments and indentation stripped: same
code), the weight packers, prepare / _make_scratch / kernel_fn. Drops: the module docstring, TypedDicts, the BW
microbenchmark source, the diagnostics and the context-binding wrapper (the layer binds its own context).
Patches: (1) the local expert offset comes from a device int32 tensor (the layer's data["local_start"] varies per
input): okc_run takes `torch::Tensor lo_t` instead of `int64_t lo`, and the kernel reads __ldg(p.lo_ptr);
(2) TINY / TINY2 / MID builds off (the layer calls it only above 32 tokens); (3) PDL a module flag set by the layer.
Every module-level name gets the prefix _X_.
usage: python dev/ext_slim.py SRC OUT"""
import ast, io, re, sys, tokenize

SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()
lines = s.split("\n")
tree = ast.parse(s)

# ---- header (license notices) = the leading comment block, kept verbatim
hdr = []
for l in lines:
    if l.startswith("#"):
        hdr.append(l)
    else:
        break
assert any("Apache" in l for l in hdr), hdr

DROP_NAMES = {"Weights", "Config", "Inputs", "BW_SRC", "_gen_input", "_time_graph", "_diag_bw", "_diag", "_context_api",
              "_context_check", "_bind_context", "_context_parent_kernel", "_CONTEXT_TLS", "_CONTEXT_API", "DIAG",
              "DIAG_VARIANTS", "DIAG_BW", "DIAG_BW_MODES"}


def node_names(n):
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        return {n.name}
    if isinstance(n, ast.Assign):
        out = set()
        for t in n.targets:
            for x in ast.walk(t):
                if isinstance(x, ast.Name):
                    out.add(x.id)
                if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name):
                    out.add(x.value.id + "[]")
        return out
    if isinstance(n, (ast.AnnAssign, ast.AugAssign)) and isinstance(n.target, ast.Name):
        return {n.target.id}
    return set()


kept = []
seen_kernel_fn = False
for n in tree.body:
    if isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant) and isinstance(n.value.value, str):
        continue   # module docstring
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        mods = [a.name for a in n.names]
        if isinstance(n, ast.ImportFrom) and n.module == "typing":
            continue
        if any(m.startswith("ctypes") or m.startswith("threading") for m in mods):
            continue
    nm = node_names(n)
    if nm & DROP_NAMES:
        continue
    if "ALT_SRCS[]" in nm:
        continue   # out-of-tree experiment sources (diagnostics)
    if isinstance(n, ast.FunctionDef) and n.name == "kernel_fn":
        if seen_kernel_fn:
            continue   # the context-binding wrapper
        seen_kernel_fn = True
    seg = lines[n.lineno - 1:n.end_lineno]
    # drop function docstrings
    if isinstance(n, ast.FunctionDef) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(
            getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str) and len(n.body) > 1:
        d = n.body[0]
        a, b = d.lineno - n.lineno, d.end_lineno - n.lineno
        seg = seg[:a] + seg[b + 1:]
    kept.append("\n".join(seg))
body = "\n\n".join(kept) + "\n"
# references to dropped names inside kept code: the diagnostics branch of prepare
assert body.count("    if DIAG:\n        _diag(state, weights)\n") == 1
body = body.replace("    if DIAG:\n        _diag(state, weights)\n", "")
for nm_ in DROP_NAMES:
    for m_ in re.finditer(r"(?<![\w.])" + re.escape(nm_) + r"(?!\w)", body):
        raise SystemExit(f"dropped name still referenced: {nm_} at {body[max(0, m_.start() - 60):m_.end() + 20]!r}")


sys.path.insert(0, __import__("os").path.dirname(__file__))
from cstrip import strip_c   # noqa: E402


def repl_src(body, name):
    m = re.search(r"^" + name + r" = r'''", body, re.M)
    assert m, name
    a = m.end()
    b = body.index("'''", a)
    return body[:a] + "\n" + strip_c(body[a:b]) + body[b:]


body = repl_src(body, "CUDA_SRC")

# ---- patches
n0 = body.count("p.lo")
body = re.sub(r"\bp\.lo\b(?!_)", "__ldg(p.lo_ptr)", body)
body = body.replace("int M, lo, nloc;", "int M, lo, nloc;\nconst int* lo_ptr;", 1)
assert "const int* lo_ptr;" in body
old = "torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid"
assert body.count(old) == 2, body.count(old)   # CUDA definition + CPP declaration
body = body.replace(old, "torch::Tensor tw, torch::Tensor out, torch::Tensor lo_t, int64_t nloc, int64_t grid")
o2 = "p.M = (int)x.size(0); __ldg(p.lo_ptr) = (int)lo; p.nloc = (int)nloc;"
assert o2 in body, "launcher lo assignment"
body = body.replace(o2, "p.M = (int)x.size(0); p.lo = 0; p.lo_ptr = (const int*)lo_t.data_ptr(); p.nloc = (int)nloc;")
# python call site: lo from the caller (a device tensor)
old_call = 'state["lo"], state["cnt"], state["grid"])'
assert body.count(old_call) == 1
body = body.replace(old_call, 'data["local_start"], state["cnt"], state["grid"])')
assert body.count('assert cfg["local_start"] == state["lo"]') == 1
body = body.replace('    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]\n', "")
body = body.replace('    cfg = data["config"]\n', "")
# v300: LFIN (layer final pass) patch
import ext_lfin  # noqa: E402
body = ext_lfin.apply(body)
# module name (distinct from the moe session's builds)
body = body.replace('name=f"okc_moe_w4a16_v216x_{tag}_sm{arch}"', 'name=f"muse_layer_xmoe_{tag}_sm{arch}"')
assert "muse_layer_xmoe_" in body

# ---- prefix module-level names
tree2 = ast.parse(body)
names, imported = set(), set()
for node in tree2.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        names.add(node.name)
    elif isinstance(node, ast.Assign):
        for t in node.targets:
            for x in ast.walk(t):
                if isinstance(x, ast.Name):
                    names.add(x.id)
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
        names.add(node.target.id)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        for a in node.names:
            imported.add((a.asname or a.name).split(".")[0])
names -= imported
PFX = "_X_"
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
# smaller variants off; PDL on by default in the layer (the kernel waits on griddepcontrol.wait)
body2 += ("\n_X_TINY_DEFINES = ()\n_X_TINY2_DEFINES = ()\n_X_MID_DEFINES = ()\n_X_DIAG = False\n_X_PDL = True\n")
res = ("\n".join(hdr) + "\n# Muse Spark Open Kernel Challenge (OKC) kernels - team alygg77, Copyright 2026 alygg77 (NOTICE). Embedded\n"
       "# here with comments stripped, diagnostics removed, module-level names prefixed _X_ and the local expert offset\n"
       "# read from a device tensor; the algorithm and the tuned flags are unchanged.\n" + body2)
compile(res, OUT, "exec")
open(OUT, "w").write(res)
print("wrote", OUT, len(res.encode()), "bytes; p.lo sites", n0, "; renamed", len(names))
