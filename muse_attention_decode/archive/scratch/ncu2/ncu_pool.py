# one profiled kernel_fn call (after warmup + L2 flush): python ncu_pool.py impl.py case_index pool(0 = real)
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
pool = int(sys.argv[3])
if pool:
    pt = data["page_table"]; data["page_table"] = torch.where(pt >= 0, pt % pool, pt)
impl.kernel_fn(data); torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
flush.sum(); torch.cuda.synchronize()
impl.kernel_fn(data); torch.cuda.synchronize()
print("done")
