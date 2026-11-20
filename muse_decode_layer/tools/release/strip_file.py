"""Strip full-line comments (// in CUDA sources, # python comment lines) from a submission file. usage: strip_file.py in out"""
import io, sys, tokenize
src = open(sys.argv[1]).read()
s1 = "\n".join(l for l in src.split("\n") if not l.strip().startswith("//"))
drop = {t.start[0] for t in tokenize.generate_tokens(io.StringIO(s1).readline)
        if t.type == tokenize.COMMENT and t.line.strip().startswith("#") and t.start[0] > 1}
out = "\n".join(l for i, l in enumerate(s1.split("\n"), 1) if i not in drop)
open(sys.argv[2], "w").write(out)
print(sys.argv[2], len(out))
