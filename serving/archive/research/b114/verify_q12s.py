#!/usr/bin/env python3
"""b114 task S proofs: patch-PL9q12s.diff = patch-PL9q12.diff minus comment text, no code change.
    verify_q12s.py OLD_TREE NEW_TREE OLD_PATCH NEW_PATCH [--negative]
OLD_TREE / NEW_TREE: directories holding python/sglang (base + each patch).
  (a) every .py the patch touches: ast.dump(ast.parse(old)) == ast.dump(ast.parse(new)) (docstrings included);
  (b) every .cuh / .cu / .h it touches: `gcc -fpreprocessed -dD -E -P -x c++` outputs byte-identical (raw), and
      rig/bench/proj_comment_check.py's two checks (gcc token stream; literal-aware comment-stripped code lines);
      no __LINE__ / __FILE__ / __COUNTER__ in those headers;
  (c) per file, the new patch's removed (-) lines equal the old patch's; its added (+) lines are an order-preserving
      subsequence of the old patch's added lines; every added line it drops is a comment-only or blank line;
      no added line over 400 chars, ASCII only, files only under python/sglang and none under srt/model_loader;
  (d) sizes and sha256; bytes removed per file.
--negative: also runs the checkers on a copy of NEW_TREE with one code token changed in one .py and one .cuh file
  (each must FAIL).
"""
import ast
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, "/home/ubuntu/okc-work/serving/rig/bench")
import proj_comment_check as pcc  # noqa: E402


def sections(patch):
    out = {}
    for part in re.split(r"(?=^diff --git )", open(patch).read(), flags=re.M):
        if part:
            out[part.split("\n", 1)[0].split(" b/", 1)[1]] = part
    return out


def hunk_lines(part):
    plus, minus = [], []
    lines = part.split("\n")
    i = 0
    while i < len(lines):
        m = re.match(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@", lines[i])
        if m:
            o = int(m.group(1)) if m.group(1) is not None else 1
            n = int(m.group(2)) if m.group(2) is not None else 1
            while o > 0 or n > 0:
                i += 1
                h = lines[i]
                if h.startswith("\\"):
                    continue
                if h[:1] == " ":
                    o -= 1; n -= 1
                elif h[:1] == "-":
                    minus.append(h[1:]); o -= 1
                elif h[:1] == "+":
                    plus.append(h[1:]); n -= 1
        i += 1
    return plus, minus


def comment_or_blank(line, path):
    s = line.strip()
    if not s:
        return True
    if path.endswith(".py"):
        return s.startswith("#")
    return s.startswith(("//", "/*", "*")) and not s.startswith("*reinterpret") and not re.match(r"\*\s*\w+\s*=", s)


def gcc_raw(path):
    return subprocess.run(["gcc", "-fpreprocessed", "-dD", "-E", "-P", "-x", "c++", path], check=True,
                          capture_output=True).stdout


def code_checks(old, new, files):
    ok, rows = True, []
    for f in files:
        a, b = f"{old}/{f}", f"{new}/{f}"
        if f.endswith(".py"):
            same = ast.dump(ast.parse(open(a).read())) == ast.dump(ast.parse(open(b).read()))
            rows.append(f"  (a) {f}: AST identical {same}")
        elif f.endswith((".cuh", ".cu", ".h")):
            raw = gcc_raw(a) == gcc_raw(b)
            tok = pcc.gcc_tokens(a) == pcc.gcc_tokens(b)
            lines = pcc.code_lines(a) == pcc.code_lines(b)
            line_macros = re.findall(r"__LINE__|__FILE__|__COUNTER__", open(b).read())
            same = raw and tok and lines and not line_macros
            rows.append(f"  (b) {f}: gcc -fpreprocessed output byte-identical {raw}, token stream identical {tok}, "
                        f"code lines identical {lines}, __LINE__/__FILE__/__COUNTER__ uses {len(line_macros)}")
        else:
            same = open(a, "rb").read() == open(b, "rb").read()
            rows.append(f"  {f}: bytes identical {same}")
        ok &= same
    return ok, rows


def main():
    old, new, op, np_ = sys.argv[1:5]
    so, sn = sections(op), sections(np_)
    ok = True
    files = sorted(so)
    print(f"files: old patch {len(so)}, new patch {len(sn)}, same set {set(so) == set(sn)}")
    ok &= set(so) == set(sn)
    cok, rows = code_checks(f"{old}/python/sglang", f"{new}/python/sglang",
                            [f[len("python/sglang/"):] for f in files])
    print("\n".join(rows))
    ok &= cok
    print("(c) patch structure")
    total = 0
    for f in files:
        po, mo = hunk_lines(so[f])
        pn, mn = hunk_lines(sn[f])
        same_minus = mo == mn
        it, sub, dropped = iter(enumerate(po)), True, []
        j = 0
        for line in pn:
            while j < len(po) and po[j] != line:
                dropped.append(po[j]); j += 1
            if j == len(po):
                sub = False; break
            j += 1
        dropped += po[j:]
        only_comments = all(comment_or_blank(x, f) for x in dropped)
        saved = len(so[f]) - len(sn[f])
        total += saved
        good = same_minus and sub and only_comments
        ok &= good
        if saved or not good:
            print(f"  {f}: -{saved} B; removed stock lines unchanged {same_minus}; added lines a subsequence {sub}; "
                  f"{len(dropped)} dropped added lines all comment / blank {only_comments}")
    text = open(np_).read()
    long_lines = sum(1 for x in text.split("\n") if x.startswith("+") and len(x) > 400)
    ascii_ok = all(ord(c) < 128 for c in text)
    heads = re.findall(r"^diff --git a/(\S+)", text, flags=re.M)
    outside = [h for h in heads if not h.startswith("python/sglang/") or "srt/model_loader/" in h]
    print(f"  added lines over 400 chars {long_lines}; ASCII only {ascii_ok}; files outside python/sglang or under "
          f"model_loader {outside}")
    ok &= long_lines == 0 and ascii_ok and not outside
    for p in (op, np_):
        print(f"(d) {os.path.basename(p)}: {os.path.getsize(p)} B sha256 {hashlib.sha256(open(p, 'rb').read()).hexdigest()}")
    print(f"    removed {os.path.getsize(op) - os.path.getsize(np_)} B (sum over files {total})")
    if "--negative" in sys.argv:
        neg = tempfile.mkdtemp(prefix="b114neg")
        shutil.copytree(f"{new}/python/sglang", f"{neg}/python/sglang", symlinks=True)
        for f, old_tok, new_tok in (("srt/layers/layernorm_sp.py", "_MAX_PARTS = 8", "_MAX_PARTS = 9"),
                                    ("kernels/jit/csrc/muse_spark/expert_lending.cuh", "threadIdx.x", "threadIdx.y")):
            p = f"{neg}/python/sglang/{f}"
            t = open(p).read()
            assert old_tok in t, (f, old_tok)
            open(p, "w").write(t.replace(old_tok, new_tok, 1))
            nok, nrows = code_checks(f"{new}/python/sglang", f"{neg}/python/sglang", [f])
            print(f"(e) negative control, {f}: '{old_tok}' -> '{new_tok}': checker {'FAILS as it should' if not nok else 'PASSES: BLIND'}")
            print("\n".join(nrows))
            ok &= not nok
    print(f"ALL CHECKS PASS: {ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
