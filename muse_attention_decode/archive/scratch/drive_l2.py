# Run one case with the page table remapped into an L2-resident set (for ncu, compute-bound view)
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
pt = data["page_table"]; data["page_table"] = torch.where(pt >= 0, pt % 32768, pt)
for _ in range(int(sys.argv[3]) if len(sys.argv) > 3 else 3):
    impl.kernel_fn(data)
torch.cuda.synchronize()
