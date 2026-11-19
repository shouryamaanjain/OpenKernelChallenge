#!/usr/bin/env python3
"""b114: prove that snap-PL9q13 = PL9q12 - F1 + the unread-work piece, and nothing else in code.
    identity_check_q13.py STAGE1_PATCH CANDIDATE_PATCH
STAGE1 = base 297e54fd + STAGE1_PATCH (PL9q12 with F1 removed, before the piece); CAND = base + CANDIDATE_PATCH.
  1. STAGE1 against snap-PL9q12: only F1 differs (its two new files gone; kernels/ops/layernorm/__init__.py and
     muse_spark_layers.py back to base bytes; muse_spark.py = PL9q12's without the warm-up block, in code); every other
     file byte-identical.
  2. STAGE1 against snap-PL9q12a (the F1-free line with fewer comment trims): every file equal in code (.py: AST
     without docstrings; .cuh: gcc token stream + comment-stripped lines); same file set.
  3. CAND against STAGE1: only the piece's three files differ (code diff printed for review); every other file
     byte-identical.
  4. CAND against snap-PL9q13: byte-identical (the snapshot is the patch).
  5. Negative control: one changed token in a copy of STAGE1's muse_spark.py must fail check 2.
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
F1_NEW = {"kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh", "kernels/ops/layernorm/muse_spark_rms_norm.py"}
F1_TO_BASE = {"kernels/ops/layernorm/__init__.py", "srt/layers/muse_spark/muse_spark_layers.py"}
WARM_FILE = "srt/models/muse_spark.py"
WARM_UP = """        # The JIT RMSNorm builds one kernel per (width, weight) variant at first use.
        for module in self.modules():
            if isinstance(module, MuseSpark1xRMSNorm):
                row = torch.zeros(
                    (1, module.hidden_size), dtype=torch.bfloat16, device=device
                )
                module(row)
"""
PIECE = {"srt/models/muse_spark.py", "srt/layers/layernorm_sp.py", "srt/speculative/dflash_worker_v2.py"}


def code(text):
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def same_code(a, b):
    if a.endswith(".py"):
        return code(open(a).read()) == code(open(b).read())
    if a.endswith((".cuh", ".cu", ".h")):
        return pcc.gcc_tokens(a) == pcc.gcc_tokens(b) and pcc.code_lines(a) == pcc.code_lines(b)
    return open(a, "rb").read() == open(b, "rb").read()


def files(root):
    out = set()
    for d, _, fs in os.walk(root):
        if "__pycache__" in d:
            continue
        out |= {os.path.relpath(os.path.join(d, f), root) for f in fs if not f.endswith((".pyc", ".so"))}
    return out


def tree_from(patch, tag):
    d = tempfile.mkdtemp(prefix=f"b114{tag}")
    subprocess.run(["git", "-C", f"{S}/sglang", "worktree", "add", "--detach", d + "/wt", "297e54fd"], check=True,
                   capture_output=True)
    subprocess.run(["git", "apply", patch], cwd=d + "/wt", check=True)
    out = d + "/sglang"
    shutil.copytree(d + "/wt/python/sglang", out, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["git", "-C", f"{S}/sglang", "worktree", "remove", "--force", d + "/wt"], check=True)
    return out


def differing(a, b):
    fa, fb = files(a), files(b)
    return fa, fb, sorted(f for f in fa & fb if not filecmp.cmp(f"{a}/{f}", f"{b}/{f}", shallow=False))


def check2(st, q12a):
    fs, fa, diff = differing(st, q12a)
    ok = fs == fa
    bad = [f for f in diff if not same_code(f"{st}/{f}", f"{q12a}/{f}")]
    return ok and not bad, len(diff), bad, sorted(fs ^ fa)


def main():
    stage1, cand = tree_from(sys.argv[1], "s1"), tree_from(sys.argv[2], "c")
    q12, q12a, q13 = (f"{S}/snap-{t}/python/sglang" for t in ("PL9q12", "PL9q12a", "PL9q13"))
    base = tempfile.mkdtemp(prefix="b114base")
    subprocess.run(["git", "-C", f"{S}/sglang", "worktree", "add", "--detach", base + "/wt", "297e54fd"], check=True,
                   capture_output=True)
    ok = True
    # 1
    fs, fq, diff = differing(stage1, q12)
    r1 = (fq - fs == F1_NEW) and not (fs - fq)
    for f in diff:
        if f in F1_TO_BASE:
            same = filecmp.cmp(f"{stage1}/{f}", f"{base}/wt/python/sglang/{f}", shallow=False)
            print(f"  1. {f}: equals base bytes: {same}")
            r1 &= same
        elif f == WARM_FILE:
            t = open(f"{q12}/{f}").read()
            same = t.count(WARM_UP) == 1 and code(t.replace(WARM_UP, "")) == code(open(f"{stage1}/{f}").read())
            print(f"  1. {f}: PL9q12's without the warm-up block, in code: {same}")
            r1 &= same
        else:
            print(f"  1. UNEXPECTED difference: {f}")
            r1 = False
    print(f"1. STAGE1 vs snap-PL9q12: removed files {sorted(fq - fs)}; differing files {diff}: {'PASS' if r1 else 'FAIL'}")
    ok &= r1
    # 2
    r2, n2, bad, setdiff = check2(stage1, q12a)
    print(f"2. STAGE1 vs snap-PL9q12a: {n2} files differ in bytes, code differs in {bad}, file-set difference {setdiff}: "
          f"{'PASS' if r2 else 'FAIL'}")
    ok &= r2
    # 3
    fs, fc, diff = differing(stage1, cand)
    r3 = fs == fc and set(diff) <= PIECE
    print(f"3. CAND vs STAGE1: differing files {diff}, file-set difference {sorted(fs ^ fc)}: {'PASS' if r3 else 'FAIL'}")
    for f in diff:
        a, b = open(f"{stage1}/{f}").read().splitlines(), open(f"{cand}/{f}").read().splitlines()
        d = [x for x in difflib.unified_diff(a, b, lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
        print(f"   {f}: {len(d)} changed lines")
        for x in d:
            print(f"      {x}")
    ok &= r3
    # 4
    fq13, fc2, diff = differing(q13, cand)
    r4 = fq13 == fc2 and not diff
    print(f"4. CAND vs snap-PL9q13: differing {diff}, file-set difference {sorted(fq13 ^ fc2)}: {'PASS' if r4 else 'FAIL'}")
    ok &= r4
    # 5
    neg = tempfile.mkdtemp(prefix="b114neg") + "/sglang"
    shutil.copytree(stage1, neg, symlinks=True)
    p = f"{neg}/{WARM_FILE}"
    t = open(p).read()
    assert t.count("_PULL_MIN_RATE") == 0
    old = "num_rows >= _SP_LENDING_MIN_TOKENS"
    assert t.count(old) == 1
    open(p, "w").write(t.replace(old, "num_rows > _SP_LENDING_MIN_TOKENS"))
    r5, _, bad5, _ = check2(neg, q12a)
    print(f"5. negative control (one token changed in muse_spark.py): check 2 {'FAILS as it should' if not r5 else 'PASSES: BLIND'} "
          f"(flagged {bad5})")
    ok &= not r5
    subprocess.run(["git", "-C", f"{S}/sglang", "worktree", "remove", "--force", base + "/wt"], check=True)
    print(f"ALL CHECKS PASS: {ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
