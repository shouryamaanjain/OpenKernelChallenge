#!/usr/bin/env python3
"""Bytes of prose (comments, docstrings) on the ADDED lines of a patch, per file, incl. one-line comments.
    prose_bytes.py PATCH.diff TREE"""
import ast, io, re, sys, tokenize
d = open(sys.argv[1]).read(); tree = sys.argv[2].rstrip("/")
tot = 0; rows = []
for f in re.split(r"^(?=diff --git )", d, flags=re.M):
    if not f.startswith("diff --git"): continue
    name = f.split()[2][2:]
    added = set()  # line numbers (new file) of added lines
    ln = 0
    for l in f.splitlines():
        m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)", l)
        if m: ln = int(m.group(1)); continue
        if l.startswith("+++") or l.startswith("---") or l.startswith("diff ") or l.startswith("index ") or l.startswith("new file"): continue
        if l.startswith("+"): added.add(ln); ln += 1
        elif l.startswith(" "): ln += 1
    src = open(f"{tree}/{name}").read(); lines = src.split("\n")
    pb = 0; cb_lines = 0
    if name.endswith(".py"):
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT and tok.start[0] in added: pb += len(tok.string) + 1
        t = ast.parse(src)
        for node in ast.walk(t):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and node.body:
                x = node.body[0]
                if isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant) and isinstance(x.value.value, str):
                    for i in range(x.lineno, x.end_lineno + 1):
                        if i in added: pb += len(lines[i - 1]) + 1
    elif name.endswith((".cuh", ".cu", ".h", ".cpp")):
        # comment text on added lines: strip strings-free approximation
        text = src
        for m in re.finditer(r"//[^\n]*|/\*.*?\*/", text, flags=re.S):
            s = text.count("\n", 0, m.start()) + 1
            if s in added: pb += len(m.group(0)) + 1
    tot += pb; rows.append((pb, name))
for pb, n in sorted(rows, reverse=True):
    if pb: print(f"{pb:7d} {n}")
print("total", tot)
