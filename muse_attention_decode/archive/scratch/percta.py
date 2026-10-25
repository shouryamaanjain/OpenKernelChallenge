# Per-CTA timeline rows (instrumented impl with DBG [CTA][16] globaltimer stamps)
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for rep in range(4):
    impl.DBG.zero_(); flush.sum(); torch.cuda.synchronize()
    impl.kernel_fn(data); torch.cuda.synchronize()
d = impl.DBG.view(-1, 16).cpu()
d = d[d[:, 0] > 0]
t0 = d[:, 0].min()
names = sys.argv[3].split(",")
print("cta " + " ".join(f"{n[:9]:>9s}" for n in names))
for c in range(min(d.shape[0], 20)):
    print(f"{c:3d} " + " ".join(f"{(d[c, i] - t0) / 1000.0:9.2f}" if d[c, i] > 0 else "        -" for i in range(len(names))))
