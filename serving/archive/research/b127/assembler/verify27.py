#!/usr/bin/env python3
"""Verify patch-PL9q27.diff and tree-cand27 (CPU only; touches nothing outside research/b127/assembler).
  1. size <= 400,000; sha256; ASCII; no added line over 400 chars; every path under python/sglang/, none under
     srt/model_loader/, no __pycache__; default 3-line context (every hunk of a modified file has 3 lines of context).
  2. applies with `git apply` to a fresh `git archive` of 297e54fd and reproduces tree-cand27's python/sglang file for
     file (diff -r, and the same file set).
  3. against tree-cand26: byte-identical everywhere except dflash.py and the worker; AST identical for every other
     .py; the worker's AST differs in exactly one node: the shape argument of lookup_best's new_full.
  4. ruff format --check (uvx ruff@0.15.1, as rig/build_patch.sh) and isort --check-only (repo settings) on the two
     files; line lengths of dflash.py.
"""
import ast
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

S = "/home/ubuntu/okc-work/serving"
A = f"{S}/research/b127/assembler"
C = f"{A}/tree-cand27/python/sglang"
B26 = f"{S}/research/b119/tree-cand26/python/sglang"
PATCH = f"{A}/patch-PL9q27.diff"
K = "kernels/ops/speculative/dflash.py"
WK = "srt/speculative/dflash_worker_v2.py"
ok = True


def report(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{'PASS' if good else 'FAIL'}  {name}{': ' + detail if detail else ''}")


def files(root):
    out = set()
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        out |= {os.path.relpath(os.path.join(d, f), root) for f in fs if not f.endswith(".pyc")}
    return out


def ast_diffs(a, b, path="", out=None):
    """Minimal differing subtrees of two ASTs (attributes ignored)."""
    out = [] if out is None else out
    if type(a) is not type(b):
        out.append((path, a, b))
    elif isinstance(a, ast.AST):
        kids = [(f, getattr(a, f, None), getattr(b, f, None)) for f in a._fields]
        if any(isinstance(x, list) and len(x) != len(y) for _, x, y in kids):
            out.append((path, a, b))  # a list changed length: this node is the minimal subtree
            return out
        for f, x, y in kids:
            ast_diffs(x, y, f"{path}.{f}", out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((path, a, b))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                ast_diffs(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append((path, a, b))
    return out


text = open(PATCH).read()
raw = open(PATCH, "rb").read()
size = len(raw)
print(f"patch {PATCH}\n  size {size} B, sha256 {hashlib.sha256(raw).hexdigest()}")
report("size <= 400,000", size <= 400_000, f"{size} B ({400_000 - size:+d} B headroom)")
report("ASCII only", all(c < 128 for c in raw))
long_lines = [x for x in text.split("\n") if x.startswith("+") and len(x) > 400]
report("no added line over 400 chars", not long_lines, f"{len(long_lines)} over; longest added "
       f"{max(len(x) for x in text.split(chr(10)) if x.startswith('+'))}")
heads = re.findall(r"^diff --git a/(\S+) b/(\S+)$", text, flags=re.M)
bad_paths = [h for h in heads if not (h[0].startswith("python/sglang/") and h[1].startswith("python/sglang/"))
             or "srt/model_loader/" in h[0] + h[1] or "__pycache__" in h[0] + h[1]]
report("paths under python/sglang/, none in srt/model_loader/, no __pycache__", not bad_paths,
       f"{len(heads)} files" + (f" BAD {bad_paths}" if bad_paths else ""))
# context: in modified files every hunk starts with 3 context lines unless it starts at line 1 (U1 would show 1)
ctx_bad = 0
for part in re.split(r"(?=^diff --git )", text, flags=re.M):
    if "\nnew file mode" in part.split("@@", 1)[0]:
        continue
    for h in re.finditer(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@[^\n]*\n((?:[ +\-\\][^\n]*\n?)*)", part, flags=re.M):
        start, body = int(h.group(1)), h.group(2).split("\n")
        lead = 0
        for x in body:
            if x.startswith(" "):
                lead += 1
            else:
                break
        if lead < 3 and start != 1:
            ctx_bad += 1
report("default 3-line context (no -U1)", ctx_bad == 0, f"{ctx_bad} hunks with short leading context")

tmp = tempfile.mkdtemp(prefix="v27", dir=A)
try:
    subprocess.run(f"git -C {S}/rig/upstream/base-wt archive HEAD python/sglang | tar -x -C {tmp}", shell=True,
                   check=True)
    head = subprocess.run(["git", "-C", f"{S}/rig/upstream/base-wt", "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    r1 = subprocess.run(["git", "apply", "--check", PATCH], cwd=tmp, capture_output=True, text=True)
    r2 = subprocess.run(["git", "apply", PATCH], cwd=tmp, capture_output=True, text=True) if r1.returncode == 0 else r1
    report(f"applies cleanly to pristine {head[:8]}", r1.returncode == 0 and r2.returncode == 0,
           (r1.stderr + r2.stderr).strip()[:300])
    d = subprocess.run(["diff", "-r", "-q", "-x", "__pycache__", "-x", "*.pyc", f"{tmp}/python/sglang", C],
                       capture_output=True, text=True)
    report("applied tree == tree-cand27 file for file", d.returncode == 0 and files(f"{tmp}/python/sglang") == files(C),
           d.stdout.strip()[:300])
finally:
    shutil.rmtree(tmp)

f27, f26 = files(C), files(B26)
report("same file set as tree-cand26", f27 == f26, str(sorted(f27 ^ f26)[:10]))
differ = sorted(f for f in f27 & f26 if open(f"{C}/{f}", "rb").read() != open(f"{B26}/{f}", "rb").read())
report("bytes differ from tree-cand26 only in dflash.py and the worker", set(differ) <= {K, WK}, str(differ))
ast_bad = []
for f in sorted(f27 & f26):
    if f.endswith(".py") and f not in (K, WK):
        if f in differ and ast.dump(ast.parse(open(f"{C}/{f}").read())) != ast.dump(ast.parse(open(f"{B26}/{f}").read())):
            ast_bad.append(f)
report("AST identical to tree-cand26 for every other .py", not ast_bad, str(ast_bad))
wd = ast_diffs(ast.parse(open(f"{B26}/{WK}").read()), ast.parse(open(f"{C}/{WK}").read()))
one = len(wd) == 1 and ast.unparse(wd[0][1]) == "(rows,)" and ast.unparse(wd[0][2]) == "(2, rows)"
report("worker AST differs in exactly one node: (rows,) -> (2, rows)", one,
       "; ".join(f"{p}: {ast.unparse(x) if isinstance(x, ast.AST) else x!r} -> "
                 f"{ast.unparse(y) if isinstance(y, ast.AST) else y!r}" for p, x, y in wd)[:400])
kd = ast_diffs(ast.parse(open(f"{B26}/{K}").read()), ast.parse(open(f"{C}/{K}").read()))
print(f"INFO  dflash.py AST differs from tree-cand26 in {len(kd)} subtrees; bytes {os.path.getsize(f'{B26}/{K}')} -> "
      f"{os.path.getsize(f'{C}/{K}')}; longest line {max(len(x) for x in open(f'{C}/{K}').read().split(chr(10)))}")
rf = subprocess.run(["uvx", "ruff@0.15.1", "format", "--check", f"{C}/{K}", f"{C}/{WK}"], capture_output=True, text=True)
report("ruff 0.15.1 format --check (dflash.py, worker)", rf.returncode == 0, (rf.stdout + rf.stderr).strip()[:300])
ri = subprocess.run(["uvx", "isort@7.0.0", "--settings-path", f"{S}/research/b119/tree-cand26", "--check-only",
                     f"{C}/{K}", f"{C}/{WK}"], capture_output=True, text=True)
report("isort 7.0.0 --check-only (repo settings)", ri.returncode == 0, (ri.stdout + ri.stderr).strip()[:300])
print(f"ALL CHECKS PASS: {ok}")
sys.exit(0 if ok else 1)
