import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for _ in range(3):
    impl.DBG.zero_(); flush.sum(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
d = impl.DBG.view(-1, 16).double().cpu()
for h in range(2):
    x = d[:, 8 * h: 8 * h + 5]
    x = x[x[:, 4] > 0]
    n = x[:, 4].sum()
    print(f"head {h}: steps/CTA {x[:,4].mean():.0f}  issue(pv+qk) {x[:,0].sum()/n:6.0f}  exp(+pingpong) {x[:,1].sum()/n:6.0f}  issue->pre-wait(total softmax) {x[:,2].sum()/n:6.0f}  wait0+release {x[:,3].sum()/n:6.0f}  cyc/step")
