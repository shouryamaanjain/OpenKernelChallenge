# correctness + error values on the 12 scored shapes for several impls: errcmp.py impl.py ...
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
impls = []
for k, path in enumerate(sys.argv[1:]):
    spec = importlib.util.spec_from_file_location(f"impl{k}", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); impls.append((path.split("/")[-1], m))
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
for ci, c in enumerate(cases):
    c = {k: v for k, v in c.items() if k not in ("load", "weight")}
    for seed in (c.pop("seed"), 12345):
        data = ref.generate_input(**c, seed=seed, device="cuda")
        line = f"{ci:2d} s{seed:5d} "
        for n, m in impls:
            out = m.kernel_fn(data); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, ref.collect(data, out))
            line += f"| {n[:14]:14s} {'ok' if ok else 'FAIL'} {msg[:60]} "
        print(line, flush=True)
        del data; torch.cuda.empty_cache()
