import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
real = m._module()
class Stub:
    def __init__(s): s.calls = []
    def __getattr__(s, n):
        if n.startswith("run"):
            def f(*a): s.calls.append((n, [x for x in a if not isinstance(x, torch.Tensor)]))
            return f
        return getattr(real, n)
st = Stub(); m._module = lambda: st
for ci, case in enumerate(cases):
    c = {k: v for k, v in case.items() if k not in ("load", "weight", "repeats")}
    data = ref.generate_input(**c, device="cuda")
    st.calls.clear(); m.kernel_fn(data)
    for n, a in st.calls:
        if n == "run":
            B, L, Hq, Hkv, psh, win, rope, K, C, chunk, flags, qs = a
            print(f"{ci:2d} {case['load']:>9s} {c['layer']:7s} B{B} L{L} K{K} C{C} chunk {chunk} grid {C*K*(Hkv//2)*B} (x C{C}) flags {flags:#x} maxpages {data['page_table'].shape[1]}")
        else:
            print(ci, n, a)
