"""Drop Python comments (tokenize COMMENT tokens, never string contents) and docstrings (replaced by `pass` when they
are a body's only statement) from a layer file; keeps line 1 (the okc tag) and the leading license comment block.
usage: python dev/pystrip.py in.py out.py"""
import ast, io, sys, tokenize
src = open(sys.argv[1]).read()
lines = src.split("\n")
keep_hdr = 0
while keep_hdr < len(lines) and lines[keep_hdr].startswith("#"):
    keep_hdr += 1
# docstrings: (start line, end line) of each docstring expression
t = ast.parse(src)
drop = []
for node in ast.walk(t):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and node.body:
        d = node.body[0]
        if isinstance(d, ast.Expr) and isinstance(getattr(d, "value", None), ast.Constant) and isinstance(d.value.value, str):
            if isinstance(node, ast.Module):
                continue
            drop.append((d.lineno, d.col_offset, d.end_lineno, d.end_col_offset, len(node.body) == 1))
out_lines = list(lines)
for l0, c0, l1, c1, only in sorted(drop, reverse=True):
    pre = out_lines[l0 - 1][:c0]
    post = out_lines[l1 - 1][c1:]
    repl = pre + ("pass" if only else "") + post
    out_lines[l0 - 1:l1] = [repl] if repl.strip() else []
s2 = "\n".join(out_lines)
# license / attribution notices stay: every comment block around an "EXTERNAL" banner, and any comment naming a license
# or an author of embedded code
s2l = s2.split("\n")
keep = set(range(1, keep_hdr + 1))
for i, l in enumerate(s2l):
    if l.lstrip().startswith("#") and "EXTERNAL" in l:
        a = i
        while a > 0 and s2l[a - 1].lstrip().startswith("#"):
            a -= 1
        b = i
        while b + 1 < len(s2l) and s2l[b + 1].lstrip().startswith("#"):
            b += 1
        keep.update(range(a + 1, b + 2))
KEYS = ("Apache", "Copyright", "copyright", "License", "licensed", "NOTICE", "alygg77", "vjeux", "Matsvei", "matvey", "kernarc", "Portions")
toks = list(tokenize.generate_tokens(io.StringIO(s2).readline))
res = []
for tok in toks:
    if tok.type == tokenize.COMMENT and tok.start[0] not in keep and not any(k in tok.string for k in KEYS):
        tok = tok._replace(string="")
    res.append(tok)
s3 = tokenize.untokenize(res)
s3 = "\n".join(l.rstrip() for l in s3.split("\n"))
import re
s3 = re.sub(r"\n[ \t]*\n([ \t]*\n)+", "\n\n", s3)
compile(s3, sys.argv[2], "exec")
open(sys.argv[2], "w").write(s3)
print("wrote", sys.argv[2], len(src.encode()), "->", len(s3.encode()))
