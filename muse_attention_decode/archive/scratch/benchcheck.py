# Check kernel_fn against the reference on benchmark shapes and nearby variants:
#   python benchcheck.py <impl.py> <idx>[,<idx>...] [key=value overrides, e.g. ctx=60000 spread=mixed]
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
over = {}
for a in sys.argv[3:]:
    k, v = a.split("=")
    over[k] = int(v) if v.lstrip("-").isdigit() else (float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v)
for i in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in benches[i].items() if k not in ("load", "weight")}
    case.update(over)
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    out = impl.kernel_fn(data)
    torch.cuda.synchronize()
    raw = ref.collect(data, out)
    ok, msg = ref.check_implementation(data, raw)
    print(i, "PASS" if ok else "FAIL", case, msg, flush=True)
