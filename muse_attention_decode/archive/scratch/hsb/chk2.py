import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
for i in (9, 11):
    for over in ({"kv_scale": 0.015625}, {"page": 64}, {"page": 64, "kv_scale": 0.015625}, {"page": 64, "ctx": 20000}):
        case = {k: v for k, v in benches[i].items() if k not in ("load", "weight")}
        case.update(over); seed = case.pop("seed")
        for rep in range(2):
            data = ref.generate_input(**case, seed=seed + rep, device="cuda")
            out = impl.kernel_fn(data); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, ref.collect(data, out))
            print(i, over, rep, "PASS" if ok else "FAIL", msg[:60], flush=True)
