# one kernel_fn call per benchmark case (for ncu): python run1.py <impl.py> <case>
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
c = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
case = {k: v for k, v in c.items() if k not in ("load", "weight")}; seed = case.pop("seed")
d = ref.generate_input(**case, seed=seed, device="cuda")
for _ in range(3): impl.kernel_fn(d)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
impl.kernel_fn(d)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
print("done")
