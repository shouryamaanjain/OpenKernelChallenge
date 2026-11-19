import ast, re, sys
A, B = sys.argv[1], sys.argv[2]
files = sys.argv[3:]
def strip_c(s):
    s = re.sub(r'/\*.*?\*/', '', s, flags=re.S)
    s = re.sub(r'//[^\n]*', '', s)
    return [l.strip() for l in s.split('\n') if l.strip()]
for f in files:
    a = open(f"{A}/{f}").read(); b = open(f"{B}/{f}").read()
    if f.endswith('.py'):
        da = ast.dump(ast.parse(a)); db = ast.dump(ast.parse(b))
        # docstrings are part of AST; report
        print(f, "AST-identical" if da == db else "AST-DIFFERENT")
    else:
        print(f, "code-identical (comments stripped)" if strip_c(a) == strip_c(b) else "CODE-DIFFERENT")
