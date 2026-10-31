# run kernel_fn once (after warmup and an L2 flush) for ncu: python ncu_one.py impl.py case_index
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
flush.sum(); torch.cuda.synchronize()
torch.cuda.nvtx.range_push("target")
impl.kernel_fn(data); torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()
