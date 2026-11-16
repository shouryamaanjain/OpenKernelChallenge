"""Comment and docstring bytes in a Python file, largest blocks first."""
import ast, io, sys, tokenize
path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
src = open(path).read()
lines = src.split("\n")
blocks = []
i = 0
while i < len(lines):
    if lines[i].strip().startswith("#"):
        j = i
        while j < len(lines) and lines[j].strip().startswith("#"):
            j += 1
        blocks.append((sum(len(l) + 1 for l in lines[i:j]), i + 1, j - i, "#", lines[i].strip()[:100]))
        i = j
    else:
        i += 1
tree = ast.parse(src)
for node in ast.walk(tree):
    if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
        d = node.body[0]
        if isinstance(d, ast.Expr) and isinstance(d.value, ast.Constant) and isinstance(d.value.value, str):
            sz = sum(len(l) + 1 for l in lines[d.lineno - 1:d.end_lineno])
            blocks.append((sz, d.lineno, d.end_lineno - d.lineno + 1, "doc", getattr(node, "name", "<module>")))
print(f"{path.split('/')[-1]}: {len(src)} B; comment blocks {sum(b[0] for b in blocks if b[3]=='#')} B (multi {sum(b[0] for b in blocks if b[3]=='#' and b[2]>1)}), docstrings {sum(b[0] for b in blocks if b[3]=='doc')} B (multi {sum(b[0] for b in blocks if b[3]=='doc' and b[2]>1)})")
for b in sorted(blocks, reverse=True)[:n]:
    print(f"  {b[0]:6d} B L{b[1]:5d} x{b[2]:3d} {b[3]:3s} {b[4]}")
