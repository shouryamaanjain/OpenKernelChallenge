# kernel_fn's very first call inside CUDA graph capture (no eager warm-up): module load + cluster query during capture
import importlib.util, sys, torch, json
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][7].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
s = torch.cuda.Stream()
g = torch.cuda.CUDAGraph()
try:
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            out = m.kernel_fn(data)
    g.replay(); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(data, ref.collect(data, out))
    print("capture-first:", "PASS" if ok else "FAIL", msg[:80])
except Exception as e:
    print("capture-first ERROR", repr(e)[:300])
