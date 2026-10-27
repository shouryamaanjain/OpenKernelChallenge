# Correctness on custom generate_input cases, repeated calls: vcustom.py impl "dict;dict;..."
import importlib.util, sys, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for cs in sys.argv[2].split(";"):
    case = eval(cs)
    data = ref.generate_input(**case, device="cuda")
    for rep in range(3):
        out = impl.kernel_fn(data); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, ref.collect(data, out))
        print(case, rep, "PASS" if ok else "FAIL", msg[:60], flush=True)
