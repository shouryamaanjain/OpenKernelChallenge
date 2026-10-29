# Eager correctness of one impl on custom shapes given as JSON dicts on the command line (reference check)
import importlib.util, sys, json, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for js in sys.argv[2:]:
    case = json.loads(js)
    seed = case.pop("seed", 7)
    data = ref.generate_input(**case, seed=seed, device="cuda")
    out = impl.kernel_fn(data); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(data, ref.collect(data, out))
    print(js[:90], "PASS" if ok else "FAIL", msg[:70], flush=True)
