# Stress: capture kernel_fn in a CUDA graph, then replay many times with fresh inputs copied into the captured
# buffers (as the judge does); a hang shows up as a stuck synchronize (run under `timeout`).
import sys, json, importlib.util, torch, time
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); n = int(sys.argv[3])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out = impl.kernel_fn(data)
torch.cuda.synchronize()
pool = [ref.generate_input(**case, seed=seed + 1 + i, device="cuda") for i in range(8)]
t0 = time.time()
for i in range(n):
    src = pool[i % len(pool)]
    for k, v in src.items():
        if isinstance(v, torch.Tensor) and k in data and data[k].shape == v.shape:
            data[k].copy_(v)
    g.replay()
    torch.cuda.synchronize()
    if i % 100 == 0:
        raw = ref.collect(data, out); ok, msg = ref.check_implementation(data, raw)
        print(i, "PASS" if ok else "FAIL", f"{time.time() - t0:.1f}s", flush=True)
print("done", n, f"{time.time() - t0:.1f}s")
