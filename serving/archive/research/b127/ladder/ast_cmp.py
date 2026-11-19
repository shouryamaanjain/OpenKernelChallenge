import ast, sys
a = ast.dump(ast.parse(open(sys.argv[1]).read()), include_attributes=False)
b = ast.dump(ast.parse(open(sys.argv[2]).read()), include_attributes=False)
print("AST identical" if a == b else "AST DIFFER")
