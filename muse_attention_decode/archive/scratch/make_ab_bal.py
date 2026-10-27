# make_ab.py output + the balance proxy: also time the batched full shapes with every request at the longest length
# (same page-table width as agentic: chunks unchanged, ~7.5% more keys). Usage: make_ab_bal.py out.py variants...
import subprocess, sys
out = sys.argv[1]
subprocess.check_call([sys.executable, "/home/ubuntu/okc-work/muse_attention_decode/scratch/make_ab.py"] + sys.argv[1:])
s = open(out).read()
old = """              (16, "sliding", 8, "agentic"), (16, "full", 8, "agentic"), (32, "sliding", 8, "agentic"), (32, "full", 8, "agentic")]"""
assert s.count(old) == 1
s = s.replace(old, """              (16, "sliding", 8, "agentic"), (16, "full", 8, "agentic"), (32, "sliding", 8, "agentic"), (32, "full", 8, "agentic"),
              (16, "full", 1, "fixed86"), (32, "full", 1, "fixed86"), (16, "full", 8, "fixed86"), (32, "full", 8, "fixed86")]""")
old2 = """            d = gen(B, 80000, layer, L, spread)"""
assert s.count(old2) == 1
s = s.replace(old2, """            d = gen(B, 86000, layer, L, "fixed") if spread == "fixed86" else gen(B, 80000, layer, L, spread)""")
old3 = """            prn(f"{('verify' if L == 8 else 'decode'):6s}{B:3d} {layer:8s} " + "  ".join(f"{n}: {m:8.2f}" for n, m in zip(names, med)))"""
assert s.count(old3) == 1
s = s.replace(old3, """            prn(f"{('verify' if L == 8 else 'decode'):6s}{B:3d} {layer:8s}{' ALL86K' if spread == 'fixed86' else ''} " + "  ".join(f"{n}: {m:8.2f}" for n, m in zip(names, med)))""")
open(out, "w").write(s)
print("wrote", out)
