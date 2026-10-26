# Eager correctness + hang test of one impl on given benchmark cases (run with an external timeout).
import importlib.util, sys, json, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
dbg = int(sys.argv[3]) if len(sys.argv) > 3 else 0
if dbg:
    orig = impl._module().run
    def run(*a):
        a = list(a); a[22] = a[22] | (dbg << 20); return orig(*a)
    impl._module().run = run
for i in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in benches[i].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    out = impl.kernel_fn(data); torch.cuda.synchronize()
    if dbg:
        print(i, "dbg", dbg, "ran", flush=True); continue
    raw = ref.collect(data, out)
    ok, msg = ref.check_implementation(data, raw)
    print(i, "PASS" if ok else "FAIL", msg[:80], flush=True)
