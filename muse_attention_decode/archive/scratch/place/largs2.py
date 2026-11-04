import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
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
for b in [int(x) for x in sys.argv[2].split(",")]:
    data = ref.generate_input(batch=b, ctx=80000, heads="tp8", layer="full", seed=1, q_len=int(sys.argv[3]), spread=sys.argv[4], dist="coherent", page=1, device="cuda")
    st.calls.clear(); m.kernel_fn(data)
    for n, a in st.calls:
        B, L, Hq, Hkv, psh, win, rope, K, C, chunk, flags, qs = a
        print(f"batch {b}: K{K} C{C} CTAs {K*C*B} chunk {chunk} flags {flags:#x} hsu {(flags>>36)&15} sortbit {(flags>>23)&1} maxpages {data['page_table'].shape[1]}")
