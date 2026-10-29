"""Release build of a layer file: strip full-line comments (// in CUDA sources, # python comment lines), keep line 1
(the okc problem tag), check it parses and is < 1,000,000 bytes. usage: python release.py dev_layer.py out.py"""
import ast, io, sys, tokenize
src = open(sys.argv[1]).read()
assert src.startswith("# okc: problem=muse_decode_layer"), "first line must be the okc problem tag"
s1 = "\n".join(l for l in src.split("\n") if not l.strip().startswith("//"))
drop = {t.start[0] for t in tokenize.generate_tokens(io.StringIO(s1).readline)
        if t.type == tokenize.COMMENT and t.line.strip().startswith("#") and t.start[0] > 1}
out = "\n".join(l for i, l in enumerate(s1.split("\n"), 1) if i not in drop)
ast.parse(out)
n = len(out.encode())
assert n < 1_000_000, f"{n} bytes"
open(sys.argv[2], "w").write(out)
print(sys.argv[2], n, "bytes (from", len(src.encode()), ")")
