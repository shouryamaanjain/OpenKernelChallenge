# eager-mode timing (events around kernel_fn, L2 flush before each) for module flag variants: eager.py case "F=V|..." "F=V" ...
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
ci = int(sys.argv[1]); import os; impl_path = os.environ.get("IMPL", "/work/muse_attention_decode/sub_v479.py")
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
mods = []
for k, arg in enumerate(sys.argv[2:]):
    spec = importlib.util.spec_from_file_location(f"impl{k}", impl_path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for kv in filter(None, arg.split("|")):
        kk, vv = kv.split("=", 1); setattr(m, kk, eval(vv))
    mods.append((arg, m))
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for _, m in mods: m.kernel_fn(data)
torch.cuda.synchronize()
ts = [[] for _ in mods]
for rep in range(40):
    for k, (_, m) in enumerate(mods):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); m.kernel_fn(data); b.record(); torch.cuda.synchronize()
        ts[k].append(a.elapsed_time(b) * 1e3)
for (n, _), t in zip(mods, ts): print(f"{n:30s} {statistics.median(t):8.2f}")
