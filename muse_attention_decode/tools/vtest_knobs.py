# vtest_knobs.py impl "KNOB=V,KNOB=V" cases(benchmark indices) [custom json...]: correctness with module knobs set
import importlib.util, sys, json, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for kv in sys.argv[2].split(","):
    k, v = kv.split("="); setattr(impl, k, int(v))
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
cases = []
for i in [int(x) for x in sys.argv[3].split(",") if x]:
    c = {k: v for k, v in benches[i].items() if k not in ("load", "weight")}; cases.append(c)
for js in sys.argv[4:]:
    cases.append(json.loads(js))
for case in cases:
    case = dict(case); seed = case.pop("seed", 7)
    data = ref.generate_input(**case, seed=seed, device="cuda")
    for rep in range(2):
        out = impl.kernel_fn(data); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, ref.collect(data, out))
        print(json.dumps(case)[:80], "rep", rep, "PASS" if ok else "FAIL", msg[:60], flush=True)
