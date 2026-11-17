"""Positive / negative controls for the hazard check: the PR's ten SASS cases (CPU), and a real kernel dump with a
write into a pending wgmma's A registers injected behind a wait_group 1 (must be reported).

    python3 -I research/b93/controls.py research/b93/pr50799/wgmma_rs_hazard.py research/b93/pr50799/test_wgmma_rs_hazard.py REAL.sass
"""
import ast
import importlib.util
import re
import sys

spec = importlib.util.spec_from_file_location("wgmma_rs_hazard", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
# The CASES dict literal of the test file, read without importing it (it imports sglang and pytest).
src = open(sys.argv[2]).read()
tree = ast.parse(src)
cases = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "CASES")
ok = 0
for name, (want, body) in sorted(cases.items()):
    rs, problems = mod.check_sass(f"\t\tFunction : {name}\n{body}")
    ok += len(problems) == want
    print(f"  case {name}: expected {want}, got {len(problems)} {'OK' if len(problems) == want else 'MISMATCH'}")
print(f"PR cases: {ok} of {len(cases)} as expected")

# Injection into the real dump: after the first 'WARPGROUP.DEPBAR.LE gsb0, 0x1' that follows a register-input HGMMA,
# add 'MOV <first A register of that HGMMA>, R2'.
text = open(sys.argv[3], errors="replace").read()
lines = text.split("\n")
last_a, done = None, False
out = []
for line in lines:
    out.append(line)
    m = re.search(r"HGMMA\.\S+\s+R\d+,\s+R(\d+),", line)
    if m:
        last_a = int(m.group(1))
    if not done and last_a is not None and "WARPGROUP.DEPBAR.LE gsb0, 0x1" in line:
        addr = int(re.search(r"/\*([0-9a-f]+)\*/", line).group(1), 16)
        out.append(f"        /*{addr + 8:04x}*/                   MOV R{last_a}, R2 ;")
        done = True
rs0, p0 = mod.check_sass(text)
rs1, p1 = mod.check_sass("\n".join(out))
v0 = [p for p in p0 if "A-write" in p or "acc-touch" in p]
v1 = [p for p in p1 if "A-write" in p or "acc-touch" in p]
print(f"real dump: violations {len(v0)}; with one injected write to R{last_a} behind a wait_group 1: violations {len(v1)}")
for p in v1[:2]:
    print("    ", p[:230])
