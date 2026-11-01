# run one benchmark case once with module knob overrides; report OK / error. usage: one.py IMPL CASE [K=V ...]
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1); setattr(m, k, eval(v))
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
try:
    out = m.kernel_fn(data); torch.cuda.synchronize()
    exp = ref.ref_kernel(data) if hasattr(ref, "ref_kernel") else None
    err = (out.float() - exp.float()).abs().max().item() if exp is not None else float("nan")
    print("OK", sys.argv[2:], "maxerr", err)
except Exception as e:
    print("ERR", sys.argv[2:], repr(e)[:200])
