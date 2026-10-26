# python wd_run.py <wd.py> <case> <reps> [dbgf]: eager calls + graph replays; prints watchdog records.
import sys, json, importlib.util, torch, time
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci, reps = int(sys.argv[2]), int(sys.argv[3])
impl.DBGF = int(sys.argv[4]) if len(sys.argv) > 4 else 0
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
def report(tag):
    W = impl.DBG[65536:65536 + 8 + 64 * 8].cpu().tolist()
    n = W[0]
    if n:
        print(f"{tag}: {n} watchdog records", flush=True)
        for i in range(min(n, 64)):
            r = W[8 + 8 * i: 16 + 8 * i]
            st = r[6] & 0xFFFFFFFFFFFFFFFF
            print(f"  line {r[0]} cta ({r[1]},{r[2]}) tid {r[3]} bar 0x{r[4]:x} parity {r[5]} state 0x{st:016x} waited {r[7]}", flush=True)
        impl.DBG.zero_()
        return True
    return False
t0 = time.time()
for i in range(reps):
    out = impl.kernel_fn(data); torch.cuda.synchronize()
    if report(f"eager {i}"): break
print(f"eager done {time.time() - t0:.1f}s", flush=True)
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out = impl.kernel_fn(data)
for i in range(reps):
    flush.sum(); g.replay(); torch.cuda.synchronize()
    if report(f"graph {i}"): break
print(f"graph done {time.time() - t0:.1f}s", flush=True)
