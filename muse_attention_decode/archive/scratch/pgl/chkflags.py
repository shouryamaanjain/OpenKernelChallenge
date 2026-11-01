# Correctness of kernel_fn with module flag overrides on benchmark cases (+ case overrides), repeated calls.
# usage: python chkflags.py impl.py "FLAG=val|FLAG2=val" idx[,idx...] [key=value ...]
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for kv in filter(None, sys.argv[2].split("|")):
    k, v = kv.split("=", 1); setattr(impl, k, eval(v))
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
over = {}
for a in sys.argv[4:]:
    k, v = a.split("=")
    over[k] = int(v) if v.lstrip("-").isdigit() else v
for i in [int(x) for x in sys.argv[3].split(",")]:
    case = {k: v for k, v in benches[i].items() if k not in ("load", "weight")}
    case.update(over)
    seed = case.pop("seed")
    for rep in range(3):
        data = ref.generate_input(**case, seed=seed + rep, device="cuda")
        out = impl.kernel_fn(data); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, ref.collect(data, out))
        print(i, rep, "PASS" if ok else "FAIL", {k: case[k] for k in ("batch", "ctx", "layer") if k in case}, case.get("q_len", 1), msg, flush=True)
