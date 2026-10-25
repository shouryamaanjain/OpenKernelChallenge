import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["tests"][int(sys.argv[2])]
impl.SPLIT = (1, 1)
data = ref.generate_input(**case, seed=9000 + int(sys.argv[2]), device="cuda")
out = impl.kernel_fn(data).float(); torch.cuda.synchronize()
d = impl.DBG.view(-1, 8)[:case["batch"]].cpu()
print(case)
print("per CTA [h0: badS, badO_before_pv, badO_after_pv, ntiles | h1: ...]")
print(d)
