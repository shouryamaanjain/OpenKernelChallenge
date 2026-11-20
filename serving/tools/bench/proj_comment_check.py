"""Prove that a comment-only edit of C++/CUDA files changed no code.

  python3 proj_comment_check.py OLD_DIR NEW_DIR file1.cuh file2.cuh ...

Two independent checks per file:
  1. gcc's preprocessor in "already preprocessed" mode (-fpreprocessed -dD -E -P: removes comments, expands
     nothing), whitespace collapsed (none kept around punctuation): the token streams must be identical.
  2. A literal-aware comment stripper (strings and char literals kept), trailing spaces cut, blank lines
     dropped: the remaining code lines must be identical line by line (so no code was re-wrapped either).
Also prints the byte and comment-byte counts before / after.
"""

import re
import subprocess
import sys


def gcc_tokens(path):
    out = subprocess.run(
        ["gcc", "-fpreprocessed", "-dD", "-E", "-P", "-x", "c++", path],
        check=True, capture_output=True, text=True,
    ).stdout
    # one space between word characters, none around punctuation: re-wrapped code compares equal
    return re.sub(r" ?([^\w ]) ?", r"\1", " ".join(out.split()))


def strip_comments(text):
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            seg = text[i : j + 2]
            out.append("\n" * seg.count("\n"))  # keep line structure
            i = j + 2
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out.append(text[i : j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def code_lines(path):
    text = open(path).read()
    return [ln.rstrip() for ln in strip_comments(text).split("\n") if ln.strip()]


def main():
    old_dir, new_dir, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    ok = True
    tot_old = tot_new = 0
    for f in files:
        a, b = f"{old_dir}/{f}", f"{new_dir}/{f}"
        same_tok = gcc_tokens(a) == gcc_tokens(b)
        la, lb = code_lines(a), code_lines(b)
        same_lines = la == lb
        sa, sb = len(open(a).read().encode()), len(open(b).read().encode())
        ca = sa - len(strip_comments(open(a).read()).encode())
        cb = sb - len(strip_comments(open(b).read()).encode())
        tot_old += sa
        tot_new += sb
        ok &= same_tok and same_lines
        print(f"{f}: tokens identical {same_tok}, code lines identical {same_lines} ({len(la)} lines); "
              f"bytes {sa} -> {sb} ({sb - sa:+d}); comment bytes {ca} -> {cb}")
        if not same_lines:
            for i, (x, y) in enumerate(zip(la, lb)):
                if x != y:
                    print(f"   first differing code line {i}:\n   - {x}\n   + {y}")
                    break
    print(f"total bytes {tot_old} -> {tot_new} ({tot_new - tot_old:+d}); ALL CODE IDENTICAL: {ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
