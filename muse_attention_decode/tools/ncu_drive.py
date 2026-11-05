# ncu driver: python ncu_drive.py <impl.py> <case> <calls> [dbgf]
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
if len(sys.argv) > 4: impl.DBGF = int(sys.argv[4])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
for i in range(int(sys.argv[3])):
    impl.kernel_fn(data)
torch.cuda.synchronize()
print("done")
