import importlib.util, sys, torch, time
spec = importlib.util.spec_from_file_location("m", "/work/muse_attention_decode/sub_v121.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
import json
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][9]
case = {k: v for k, v in case.items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
out = m.kernel_fn(data); torch.cuda.synchronize(); print("normal ok", flush=True)
orig = m._module().run
for f in (1, 2, 3):
    def run(*a, f=f):
        a = list(a); a[22] = a[22] | (f << 20); return orig(*a)
    m._module().run = run
    t = time.time()
    try:
        out = m.kernel_fn(data); torch.cuda.synchronize(); print("dbgf", f, "ok", round(time.time() - t, 3), flush=True)
    except Exception as e:
        print("dbgf", f, "ERR", repr(e)[:200], flush=True)
m._module().run = orig
