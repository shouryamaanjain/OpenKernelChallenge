"""Bytes of preprocessor-guarded branches in a kernel file, as diff bytes (+ and newline)."""
import re, sys
lines = open(sys.argv[1]).read().split("\n")
if lines and lines[-1] == "": lines.pop()
stack = []  # (macro_expr, branch) ; branch True = if-branch
acc = {}
total = 0
for i, l in enumerate(lines, 1):
    b = len(l.encode()) + 2
    total += b
    s = l.strip()
    m = re.match(r"#\s*(ifdef|ifndef|if)\s+(.*)", s)
    if m and not s.startswith("#include"):
        kind, expr = m.groups()
        expr = expr.split("//")[0].strip()
        if kind == "ifndef": expr = "!" + expr
        stack.append([expr, True]); key = None
    elif s.startswith("#else"):
        stack[-1][1] = False
    elif s.startswith("#endif"):
        stack.pop()
    else:
        if stack:
            key = " & ".join((e if br else f"NOT({e})") for e, br in stack)
            acc[key] = acc.get(key, 0) + b
print("total", total)
for k, v in sorted(acc.items(), key=lambda x: -x[1]):
    print(f"{v:7d}  {k}")
