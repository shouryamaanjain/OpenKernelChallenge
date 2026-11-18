#!/usr/bin/env python3
"""Prove that a PL9q12 / PL9q12a tree is PL9q11 + the listed code pieces, and otherwise differs only in prose.
    identity_check_q12.py PL9Q11_TREE CANDIDATE PIECE.diff [PIECE.diff ...]     (trees with python/sglang below them)
1. CODE_REF = PL9q11 + the pieces (patch -p1, untrimmed). Every file of CANDIDATE that differs in bytes from CODE_REF
   must differ in prose only:
     .py   AST with docstrings removed (comments are not in the AST) equal;
     .cuh  rig/bench/proj_comment_check.py's two checks (gcc token stream, comment-stripped code lines) equal.
   File sets must be equal.
2. Provenance of the pieces in CODE_REF: F1's files and the API rider's file must equal snap-V6's in code (AST /
   tokens; the F1 op wrapper after research/b104/gate_f1.py when that exists), with snap-V7's file equal to PL9q11's
   underneath; muse_spark.py must equal PL9q11's + the warm-up block; every other file the pieces touch is printed
   with its code diff for review.
"""
import ast
import difflib
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, "/home/ubuntu/okc-work/serving/rig/bench")
import proj_comment_check as pcc  # noqa: E402

S = "/home/ubuntu/okc-work/serving"
HERE = os.path.dirname(os.path.abspath(__file__))
V6_FILES = {
    "kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh",
    "kernels/ops/layernorm/muse_spark_rms_norm.py",
    "kernels/ops/layernorm/__init__.py",
    "srt/layers/muse_spark/muse_spark_layers.py",
    "srt/entrypoints/api_contract.py",
}
NEW_FILES = {"kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh", "kernels/ops/layernorm/muse_spark_rms_norm.py"}
GATED = "kernels/ops/layernorm/muse_spark_rms_norm.py"
WARM_FILE = "srt/models/muse_spark.py"
WARM_ANCHOR = """                attn._fused_qk_norm.warm_up(device=device, cos_sin_cache=rope)
"""
WARM_UP = """        # The JIT RMSNorm builds one kernel per (width, weight) variant at first use.
        for module in self.modules():
            if isinstance(module, MuseSpark1xRMSNorm):
                row = torch.zeros(
                    (1, module.hidden_size), dtype=torch.bfloat16, device=device
                )
                module(row)
"""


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


def same_code(a_path, b_path):
    if a_path.endswith(".py"):
        return code(open(a_path).read()) == code(open(b_path).read())
    if a_path.endswith((".cuh", ".cu", ".h")):
        return pcc.gcc_tokens(a_path) == pcc.gcc_tokens(b_path) and pcc.code_lines(a_path) == pcc.code_lines(b_path)
    return open(a_path).read() == open(b_path).read()


def main():
    q11, cand = (p.rstrip("/") for p in sys.argv[1:3])
    pieces = [os.path.abspath(p) for p in sys.argv[3:]]
    tmp = tempfile.mkdtemp(prefix="b104id")
    shutil.copytree(f"{q11}/python/sglang", f"{tmp}/python/sglang", symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    for p in pieces:
        r = subprocess.run(["patch", "-p1", "-s", "-i", p], cwd=tmp, capture_output=True, text=True)
        assert r.returncode == 0, (p, r.stdout, r.stderr)
    ref, c, q = f"{tmp}/python/sglang", f"{cand}/python/sglang", f"{q11}/python/sglang"
    ok = True
    print(f"pieces: {[os.path.basename(p) for p in pieces]}")
    fr, fc, fq = files(ref), files(c), files(q)
    if fr != fc:
        print("FILE SETS DIFFER (candidate vs PL9q11 + pieces):", sorted(fr ^ fc)[:20])
        ok = False
    print(f"1. candidate against PL9q11 + pieces ({len(fc)} files): prose-only differences")
    for f in sorted(f for f in fr & fc if not filecmp.cmp(f"{ref}/{f}", f"{c}/{f}", shallow=False)):
        same = same_code(f"{ref}/{f}", f"{c}/{f}")
        ok &= same
        delta = len(open(f"{c}/{f}", "rb").read()) - len(open(f"{ref}/{f}", "rb").read())
        print(f"  {f}: {delta:+6d} B  code identical: {same}")
    print("2. what the pieces change against PL9q11 (code)")
    touched = sorted((fr - fq) | {f for f in fr & fq if not filecmp.cmp(f"{ref}/{f}", f"{q}/{f}", shallow=False)})
    for f in touched:
        if f in V6_FILES:
            v6 = f"{S}/snap-V6/python/sglang/{f}"
            if f == GATED and os.path.exists(f"{HERE}/gate_f1.py"):
                gtmp = tempfile.mkdtemp(prefix="b104g")
                os.makedirs(os.path.dirname(f"{gtmp}/python/sglang/{f}"))
                shutil.copy(v6, f"{gtmp}/python/sglang/{f}")
                subprocess.run([sys.executable, f"{HERE}/gate_f1.py", gtmp], check=True, capture_output=True)
                v6, how = f"{gtmp}/python/sglang/{f}", "snap-V6's + gate_f1.py"
            else:
                how = "snap-V6's"
            same = same_code(v6, f"{ref}/{f}")
            under = f in NEW_FILES or same_code(f"{S}/snap-V7/python/sglang/{f}", f"{q}/{f}")
            ok &= same and under
            print(f"  {f}: code == {how}: {same} (snap-V7's == PL9q11's underneath: {under})")
        elif f == WARM_FILE:
            a = open(f"{q}/{f}").read()
            same = a.count(WARM_ANCHOR) == 1 and code(a.replace(WARM_ANCHOR, WARM_ANCHOR + WARM_UP)) == code(open(f"{ref}/{f}").read())
            ok &= same
            print(f"  {f}: code == PL9q11's + the warm-up block: {same}")
        else:
            a = open(f"{q}/{f}").read().splitlines() if f in fq else []
            b = open(f"{ref}/{f}").read().splitlines()
            d = [x for x in difflib.unified_diff(a, b, lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
            print(f"  {f}: other change, {len(d)} lines (review):")
            for x in d:
                print(f"      {x}")
    print(f"ALL CHECKS PASS: {ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
