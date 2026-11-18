#!/usr/bin/env python3
"""Prove that a PL9q11 tree differs from PL9q9 only by 6b (wt-pl9v's three files), change 2 (one constant) and prose.
    identity_check.py PL9Q9_TREE WT_PL9V CANDIDATE [BOUND_KIB]      (trees with python/sglang below them)
Every file whose bytes differ from PL9q9 is listed with its check:
  .py   AST with docstrings removed (comments are not in the AST): equal to PL9q9's, or, for the 6b files, to wt-pl9v's;
        muse_spark.py after putting back the one changed constant (exactly one occurrence); dflash.py against wt-pl9v's
        with the 6b fix (six_b_fix.py) applied; with BOUND_KIB, layernorm_sp.py against PL9q9's with the bound put back.
  .cuh  rig/bench/proj_comment_check.py's two checks (gcc token stream, comment-stripped code lines) against PL9q9.
"""
import ast
import filecmp
import os
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/rig/bench")
import proj_comment_check as pcc  # noqa: E402

CONST_NEW = "_SP_SORTED_BF16_MIN_TOKENS = 4096\n"
CONST_OLD = "_SP_SORTED_BF16_MIN_TOKENS = 8192\n"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import six_b_fix  # noqa: E402

SIX_B = {"srt/models/dflash.py", "srt/models/muse_spark.py", "srt/speculative/dflash_worker_v2.py"}


def code(text):
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def files(root):
    out = set()
    for d, _, fs in os.walk(root):
        if "__pycache__" in d:
            continue
        out |= {os.path.relpath(os.path.join(d, f), root) for f in fs if not f.endswith((".pyc", ".so"))}
    return out


def main():
    q9, v, c = (f"{p.rstrip('/')}/python/sglang" for p in sys.argv[1:4])
    fq9, fc = files(q9), files(c)
    ok = True
    if fq9 != fc:
        print("FILE SETS DIFFER:", sorted(fq9 ^ fc)[:20])
        ok = False
    differing = sorted(f for f in fq9 & fc if not filecmp.cmp(f"{q9}/{f}", f"{c}/{f}", shallow=False))
    print(f"{len(fq9)} files; {len(differing)} differ in bytes from PL9q9:")
    for f in differing:
        a, b = open(f"{q9}/{f}").read(), open(f"{c}/{f}").read()
        if f.endswith(".py"):
            if f in SIX_B:
                ref = open(f"{v}/{f}").read()
                if f.endswith("muse_spark.py"):
                    n = b.count(CONST_NEW)
                    b = b.replace(CONST_NEW, CONST_OLD)
                    same = n == 1 and code(b) == code(ref)
                    verdict = f"6b file: code == wt-pl9v's except the one constant 8192 -> 4096 ({n} occurrence): {same}"
                elif f.endswith("dflash.py"):
                    same = code(b) == code(six_b_fix.apply(ref))
                    verdict = f"6b file: code == wt-pl9v's + the 6b fix (one condition term): {same}; == wt-pl9v's alone: {code(b) == code(ref)}"
                else:
                    same = code(b) == code(ref)
                    verdict = f"6b file: code == wt-pl9v's: {same}; code == PL9q9's: {code(b) == code(a)}"
            elif f.endswith("layers/layernorm_sp.py") and len(sys.argv) > 4:
                new_c = f"_PASS_BYTES_PER_ROW = {int(sys.argv[4])} * 1024\n"
                n = b.count(new_c)
                same = n == 1 and code(b.replace(new_c, "_PASS_BYTES_PER_ROW = 224 * 1024\n")) == code(a)
                verdict = f"change 3: code == PL9q9's except the bound 224 -> {sys.argv[4]} KiB a row ({n} occurrence), prose otherwise: {same}"
            else:
                same = code(b) == code(a)
                verdict = f"prose only (AST == PL9q9's): {same}"
        elif f.endswith((".cuh", ".cu", ".h")):
            same = pcc.gcc_tokens(f"{q9}/{f}") == pcc.gcc_tokens(f"{c}/{f}") and pcc.code_lines(f"{q9}/{f}") == pcc.code_lines(f"{c}/{f}")
            verdict = f"comments only (gcc tokens and code lines == PL9q9's): {same}"
        else:
            same, verdict = False, "NOT CHECKED (not Python or C++)"
        ok &= same
        print(f"  {f}: {len(b) - len(a):+6d} B  {verdict}")
    sixb = [f for f in SIX_B if code(open(f"{v}/{f}").read()) != code(open(f"{q9}/{f}").read())]
    print(f"wt-pl9v's code differs from PL9q9 in: {sorted(sixb)}")
    print(f"ALL CHECKS PASS: {ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
