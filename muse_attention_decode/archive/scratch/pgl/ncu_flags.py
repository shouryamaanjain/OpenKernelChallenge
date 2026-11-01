# run kernel_fn once (after warmup + L2 flush) with module flag overrides, for ncu: ncu_flags.py impl case "F=V|..."
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for kv in filter(None, sys.argv[3].split("|")):
    k, v = kv.split("=", 1); setattr(impl, k, eval(v))
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for _ in range(3):
    flush.sum(); torch.cuda.synchronize()
    impl.kernel_fn(data); torch.cuda.synchronize()
