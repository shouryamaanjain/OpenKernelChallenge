# Run one benchmark case's kernel_fn a few times (for ncu): python drive.py <impl.py> <bench_index> [reps]
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
cases = json.load(open("/work/muse_attention_decode/cases.json"))
case = cases["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
for _ in range(reps):
    out = impl.kernel_fn(data)
torch.cuda.synchronize()
print("done", case)
