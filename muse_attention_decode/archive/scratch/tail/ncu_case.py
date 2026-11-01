# one proxy-regime (L2-resident pool) verify16 full run of the impl for ncu
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
pt = data["page_table"]; data["page_table"] = torch.where(pt >= 0, pt % 150000, pt)
for _ in range(3): impl.kernel_fn(data)
torch.cuda.synchronize()
