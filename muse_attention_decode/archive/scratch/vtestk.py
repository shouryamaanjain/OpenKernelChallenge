# Eager correctness of one impl with module knob overrides: vtestk.py "path[:K=V|K2=V2]" cases
import importlib.util, sys, json, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
path, _, sets = sys.argv[1].partition(":")
spec = importlib.util.spec_from_file_location("impl", path); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for kv in filter(None, sets.split("|")):
    kk, vv = kv.split("=", 1); setattr(impl, kk, eval(vv))
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
for i in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in benches[i].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    for rep in range(3):   # repeated calls: the LL epochs advance
        out = impl.kernel_fn(data); torch.cuda.synchronize()
        raw = ref.collect(data, out)
        ok, msg = ref.check_implementation(data, raw)
        print(i, rep, sets, "PASS" if ok else "FAIL", msg[:70], flush=True)
