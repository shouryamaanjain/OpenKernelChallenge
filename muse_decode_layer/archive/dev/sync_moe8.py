"""Replace a layer file's embedded moe8 CUDA / C++ sources with dev/moe8_src.py's (keeping the layer's #define M8_
lines), renaming the modules to TAG. python sync_moe8.py base.py out.py tag [moe8_src.py]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC, OUT, TAG = sys.argv[1:4]
M8 = sys.argv[4] if len(sys.argv) > 4 else D + "dev/moe8_src.py"
s = open(SRC).read()
m8 = open(M8).read()
m8_src = re.search(r'\nMOE8_SRC = r"""(.*?)"""\n', m8, re.S).group(1)
m8_cpp = re.search(r'\nMOE8_CPP = """(.*?)"""\n', m8, re.S).group(1)
i = s.index('\nMOE8_SRC = r"""') + len('\nMOE8_SRC = r"""')
j = s.index('"""', i)
old = s[i:j]
defs = "".join(l + "\n" for l in old.split("#include")[0].splitlines() if l.startswith("#define M8_"))
assert m8_src.startswith("\n") and "M8_NCW 16" in defs, defs
s = s[:i] + "\n" + defs + m8_src[1:] + s[j:]
i = s.index('\nMOE8_CPP = """') + len('\nMOE8_CPP = """')
j = s.index('"""', i)
assert s[i:j].strip().split("(")[0] == m8_cpp.strip().split("(")[0], "moe8 C++ entry points changed: check the call sites"
s = s[:i] + m8_cpp + s[j:]
s = re.sub(r'"muse_layer_v\d+[a-z]*(_\w+)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "defs:", defs.replace("\n", " "))
