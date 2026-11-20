"""Are two C++ / CUDA sources the same code, comments and layout aside?  (For comment-only size diets of the patch.)

    python3 rig/tools/code_equal.py OLD NEW [OLD NEW ...]
Strips // and /* */ comments (string and character literals respected), joins the rest into tokens separated by
single spaces, and compares. Exit 0 only if every pair is equal. Line numbers change, so __LINE__ users (CHECK
macros) print other numbers: nothing else can differ.
"""
import re
import sys

TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/|[^"\'/]+|/', re.S)


def code(path):
    out = []
    for m in TOKEN.finditer(open(path).read()):
        t = m.group(0)
        if t.startswith("//") or t.startswith("/*"):
            out.append(" ")
        else:
            out.append(t)
    return " ".join("".join(out).split())


ok = True
for old, new in zip(sys.argv[1::2], sys.argv[2::2]):
    a, b = code(old), code(new)
    same = a == b
    ok &= same
    print(f"{'same code' if same else 'DIFFERENT'}: {old} ({len(open(old).read())} B) vs {new} ({len(open(new).read())} B)")
    if not same:
        i = next(k for k in range(min(len(a), len(b))) if a[k] != b[k]) if a[:min(len(a), len(b))] != b[:min(len(a), len(b))] else min(len(a), len(b))
        print("  first difference near:", repr(a[max(0, i - 60):i + 60]), "|", repr(b[max(0, i - 60):i + 60]))
sys.exit(0 if ok else 1)
