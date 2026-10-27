"""Swap a layer's embedded moe8 source for a dev module's (keeping the layer's #define M8_ lines) and retag the
extension names: python build_m8swap.py base.py out.py tag [module (default moe8_src)]"""
import re, sys, importlib
sys.path.insert(0, "/home/ubuntu/okc-work/muse_decode_layer/dev"); sys.path.insert(0, "/work/muse_decode_layer/dev")
SRC, OUT, TAG = sys.argv[1:4]
mod = importlib.import_module(sys.argv[4] if len(sys.argv) > 4 else "moe8_src")
s = open(SRC).read()
i = s.index('\nMOE8_SRC = r"""') + len('\nMOE8_SRC = r"""')
j = s.index('"""', i)
defs = "".join(l + "\n" for l in s[i:j].split("#include")[0].splitlines() if l.startswith("#define M8_"))
assert mod.MOE8_SRC.startswith("\n")
s = s[:i] + "\n" + defs + mod.MOE8_SRC[1:] + s[j:]
i = s.index('\nMOE8_CPP = """') + len('\nMOE8_CPP = """')
j = s.index('"""', i)
s = s[:i] + mod.MOE8_CPP + s[j:]
s = re.sub(r'"muse_layer_v\d+[a-z0-9]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "defs:", defs.replace("\n", " "))
