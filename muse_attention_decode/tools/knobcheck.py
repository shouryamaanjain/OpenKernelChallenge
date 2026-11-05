# usage: knobcheck.py impl.py cases "K1=V1,K2=V2" [...] : correctness of kernel_fn with module knobs overridden
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
for kv in sys.argv[3:]:
    for a in kv.split(","):
        k, v = a.split("=")
        setattr(impl, k, eval(v))
    for i in [int(x) for x in sys.argv[2].split(",")]:
        case = {k: v for k, v in benches[i].items() if k not in ("load", "weight")}
        seed = case.pop("seed")
        data = ref.generate_input(**case, seed=seed, device="cuda")
        out = impl.kernel_fn(data); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, ref.collect(data, out))
        print(kv, i, "PASS" if ok else "FAIL", msg[:80], flush=True)
