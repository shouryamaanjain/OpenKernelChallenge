# Compare the launch arguments (pt_prefetch flags, K, C, chunk, ...) two submissions pass to their module's run() on the 12
# scored cases: python argcmp.py A.py B.py  (no kernel runs: the module is stubbed)
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
mods = [load(p, f"m{i}") for i, p in enumerate(sys.argv[1:3])]
class Stub:
    def __init__(self, real): self.real, self.calls = real, []
    def __getattr__(self, n):
        if n in ("run", "run_lean8s", "run_lean1s"):
            def f(*a): self.calls.append((n, tuple(x for x in a if not isinstance(x, torch.Tensor))))
            return f
        return getattr(self.real, n)
stubs = []
for m in mods:
    real = m._module()
    st = Stub(real); stubs.append(st)
    m._module = (lambda st=st: st)
same = True
for ci, case in enumerate(cases):
    c = {k: v for k, v in case.items() if k not in ("load", "weight", "repeats")}
    data = ref.generate_input(**c, device="cuda")
    outs = []
    for m, st in zip(mods, stubs):
        st.calls.clear(); m.kernel_fn(data); outs.append(list(st.calls))
    eq = outs[0] == outs[1]
    same &= eq
    print(ci, "SAME" if eq else f"DIFF {outs[0]} vs {outs[1]}")
print("ALL SAME" if same else "DIFFERENT")
