import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
W = impl.DBG.cpu().tolist()
print("records", W[0])
for i in range(min(W[0], 24)):
    r = W[8 + 8 * i: 16 + 8 * i]
    print(f"  line {r[0]} cta ({r[1]},{r[2]}) tid {r[3]} bar 0x{r[4]:x} parity {r[5]} state 0x{r[6] & 0xFFFFFFFFFFFFFFFF:016x}")
