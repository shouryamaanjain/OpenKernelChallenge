import ast, re, sys, subprocess, tempfile, os
def py_norm(path):
    src = open(path).read()
    t = ast.parse(src)
    for node in ast.walk(t):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Module)) and node.body and isinstance(node.body[0],ast.Expr) and isinstance(getattr(node.body[0],'value',None),ast.Constant) and isinstance(node.body[0].value.value,str):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(t)
def c_norm(path):
    s = open(path).read()
    s = re.sub(r'/\*.*?\*/', '', s, flags=re.S)
    s = re.sub(r'//[^\n]*', '', s)
    return '\n'.join(' '.join(l.split()) for l in s.splitlines() if l.strip())
a, b = sys.argv[1], sys.argv[2]
f = py_norm if a.endswith('.py') else c_norm
na, nb = f(a), f(b)
if na == nb: print('CODE-SAME', b)
else:
    import difflib
    d = list(difflib.unified_diff(na.splitlines(), nb.splitlines(), lineterm='', n=0))
    print('CODE-DIFF', b, len(d)); print('\n'.join(d[:int(sys.argv[3]) if len(sys.argv)>3 else 40]))
