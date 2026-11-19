# r15: compare the ASTs of every .py file either patch touches (PL9q12 tree v PL9q23 tree); C++ files compared with
# comment-only lines and blank lines removed.
import ast, os, re, sys
a, b, lst = sys.argv[1], sys.argv[2], sys.argv[3]
files = sorted(set(open(lst).read().split()))
def norm_cpp(t):
    t = re.sub(r'/\*.*?\*/', '', t, flags=re.S)
    out = []
    for line in t.splitlines():
        s = line.split('//')[0].rstrip() if '"' not in line else line.rstrip()
        if s.strip(): out.append(s)
    return out
for f in files:
    pa, pb = os.path.join(a, f), os.path.join(b, f)
    ea, eb = os.path.exists(pa), os.path.exists(pb)
    if not (ea and eb):
        print(f"{f}: only in {'q12' if ea else 'q23'}" if ea or eb else f"{f}: in neither"); continue
    ta, tb = open(pa).read(), open(pb).read()
    if ta == tb: continue
    if f.endswith('.py'):
        same = ast.dump(ast.parse(ta)) == ast.dump(ast.parse(tb))
        print(f"{f}: bytes differ, AST {'IDENTICAL' if same else 'DIFFERS'}")
    else:
        print(f"{f}: bytes differ, code-lines {'IDENTICAL' if norm_cpp(ta) == norm_cpp(tb) else 'DIFFER'}")
