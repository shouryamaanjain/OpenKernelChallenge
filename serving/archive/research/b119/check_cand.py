#!/usr/bin/env python3
"""b119 L0 / L3 checks of the candidate "PL9q12s + lookup substitution".
    check_cand.py CAND_TREE CAND_PATCH BASE_TREE(tree-q12s)
  1. patch: size <= 400,000 B; applies to a fresh 297e54fd checkout and reproduces CAND's python/sglang; no added
     line over 400 chars; ASCII only; files only under python/sglang, none under srt/model_loader; sha256.
  2. identity: CAND and BASE_TREE hold the same files; every file other than the five lookup files is byte-identical
     to BASE_TREE; the AST of every .py outside the five equals PL9q12's (wt-codex-q12; docstrings included).
  3. L3: every .cuh / .cu / .h is byte-identical to BASE_TREE (the PL9q12 wgmma hazard check carries over).
  4. bytes per changed file against patch-PL9q12s.diff; the five files' diff size against PL9q12; the switch default
     and the lookup constants as the kernel file states them.
"""
import ast
import filecmp
import hashlib
import os
import re
import subprocess
import sys
import tempfile

S = "/home/ubuntu/okc-work/serving"
FIVE = {"kernels/ops/speculative/dflash.py", "srt/models/dflash.py", "srt/speculative/dflash_worker_v2.py",
        "srt/speculative/dflash_disaggregation.py", "srt/environ.py"}
Q12 = f"{S}/wt-codex-q12/python/sglang"
Q12S_PATCH = f"{S}/research/b114/patch-PL9q12s.diff"


def files(root):
    out = set()
    for d, _, fs in os.walk(root):
        if "__pycache__" in d:
            continue
        out |= {os.path.relpath(os.path.join(d, f), root) for f in fs if not f.endswith((".pyc", ".so"))}
    return out


def sections(patch):
    out = {}
    for part in re.split(r"(?=^diff --git )", open(patch).read(), flags=re.M):
        if part:
            out[part.split("\n", 1)[0].split(" b/", 1)[1]] = part
    return out


def main():
    cand, patch, base = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3].rstrip("/")
    c, b = f"{cand}/python/sglang", f"{base}/python/sglang"
    ok = True
    text = open(patch).read()
    size = os.path.getsize(patch)
    long_lines = sum(1 for x in text.split("\n") if x.startswith("+") and len(x) > 400)
    ascii_ok = all(ord(ch) < 128 for ch in text)
    heads = re.findall(r"^diff --git a/(\S+)", text, flags=re.M)
    outside = [h for h in heads if not h.startswith("python/sglang/") or "srt/model_loader/" in h]
    tmp = tempfile.mkdtemp(prefix="b119apply")
    wt = f"{tmp}/wt"
    subprocess.run(["git", "-C", f"{S}/sglang", "worktree", "add", "--detach", wt, "297e54fd"], check=True,
                   capture_output=True)
    try:
        r = subprocess.run(["git", "apply", patch], cwd=wt, capture_output=True, text=True)
        applies = r.returncode == 0
        same = applies and subprocess.run(["diff", "-r", "-q", "-x", "__pycache__", "-x", "*.pyc", f"{wt}/python/sglang", c],
                                          capture_output=True).returncode == 0
    finally:
        subprocess.run(["git", "-C", f"{S}/sglang", "worktree", "remove", "--force", wt], capture_output=True)
        subprocess.run(["git", "-C", f"{S}/sglang", "worktree", "prune"], capture_output=True)
    p1 = size <= 400_000 and long_lines == 0 and ascii_ok and not outside and applies and same
    print(f"1. patch {patch}: {size} B (<= 400,000: {size <= 400_000}), sha256 "
          f"{hashlib.sha256(open(patch, 'rb').read()).hexdigest()}; applies to a fresh 297e54fd {applies}, reproduces "
          f"the candidate tree {same}; added lines over 400 chars {long_lines}; ASCII {ascii_ok}; files outside "
          f"python/sglang or under model_loader {outside}: {'PASS' if p1 else 'FAIL'}")
    ok &= p1
    fc, fb = files(c), files(b)
    differ = sorted(f for f in fc & fb if not filecmp.cmp(f"{c}/{f}", f"{b}/{f}", shallow=False))
    unexpected = [f for f in differ if f not in FIVE]
    ast_bad = []
    for f in sorted(fc - FIVE):
        if f.endswith(".py") and os.path.exists(f"{Q12}/{f}"):
            if ast.dump(ast.parse(open(f"{c}/{f}").read())) != ast.dump(ast.parse(open(f"{Q12}/{f}").read())):
                ast_bad.append(f)
    p2 = fc == fb and not unexpected and not ast_bad
    print(f"2. identity: file sets equal {fc == fb} {sorted(fc ^ fb)[:10]}; files that differ from tree-q12s {differ}; "
          f"outside the five {unexpected}; .py outside the five whose AST differs from PL9q12's {ast_bad}: "
          f"{'PASS' if p2 else 'FAIL'}")
    ok &= p2
    cuh = sorted(f for f in fc if f.endswith((".cuh", ".cu", ".h")))
    cuh_bad = [f for f in cuh if f not in fb or not filecmp.cmp(f"{c}/{f}", f"{b}/{f}", shallow=False)]
    print(f"3. L3: {len(cuh)} .cuh / .cu / .h files, byte-identical to tree-q12s: {not cuh_bad}"
          + (f"  *** KERNEL SOURCE CHANGED: {cuh_bad} *** (rerun research/b93/hazard_full.py)" if cuh_bad else ""))
    ok &= not cuh_bad
    print("4. bytes per changed file (candidate patch section - PL9q12s section):")
    sc, sq = sections(patch), sections(Q12S_PATCH)
    for f in sorted(set(sc) | set(sq)):
        d = len(sc.get(f, "")) - len(sq.get(f, ""))
        if d:
            print(f"   {d:+7d} B  {f}")
    print(f"   total {size - os.path.getsize(Q12S_PATCH):+d} B over PL9q12s ({os.path.getsize(Q12S_PATCH)} B)")
    for f in sorted(FIVE):
        r = subprocess.run(["diff", "-u", f"{Q12}/{f}", f"{c}/{f}"], capture_output=True, text=True).stdout
        plus = sum(1 for x in r.split("\n") if x.startswith("+") and not x.startswith("+++"))
        minus = sum(1 for x in r.split("\n") if x.startswith("-") and not x.startswith("---"))
        print(f"   {f}: +{plus} / -{minus} lines against PL9q12")
    env = open(f"{c}/srt/environ.py").read()
    m = re.search(r"SGLANG_OPT_DFLASH_LOOKUP\s*=\s*(\w+\([^)]*\))", env)
    print(f"   switch: SGLANG_OPT_DFLASH_LOOKUP = {m.group(1) if m else 'NOT FOUND'}")
    k = open(f"{c}/kernels/ops/speculative/dflash.py").read()
    consts = {n: re.search(rf"^{n}\s*=\s*(.+)$", k, flags=re.M) for n in ("N_MIN", "W")}
    print("   constants: " + ", ".join(f"{n} = {v.group(1).strip() if v else 'NOT FOUND'}" for n, v in consts.items()))
    print(f"L0 ALL CHECKS PASS: {ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
