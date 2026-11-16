"""Are two Python sources the same code, docstrings and comments aside?

    python3 py_equal.py OLD NEW [OLD NEW ...]
Parses both, drops the docstring (a leading string-constant expression) of the module and of every class and
function, and compares ast.dump without positions. Comments never reach the AST. Exit 0 only if every pair is equal.
"""
import ast
import sys


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def code(path):
    return ast.dump(strip_docstrings(ast.parse(open(path).read(), path)), include_attributes=False)


ok = True
for old, new in zip(sys.argv[1::2], sys.argv[2::2]):
    same = code(old) == code(new)
    ok &= same
    print(f"{'same code' if same else 'DIFFERENT'}: {old} ({len(open(old).read())} B) vs {new} ({len(open(new).read())} B)")
sys.exit(0 if ok else 1)
