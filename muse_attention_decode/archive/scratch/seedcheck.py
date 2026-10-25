# Run kernel_fn on one benchmark shape with many seeds (fresh seq_lens/page tables), checking each output.
import sys, json, importlib.util, torch, time
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); n = int(sys.argv[3])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight", "seed")}
for sd in range(n):
    data = ref.generate_input(**case, seed=1000 + sd, device="cuda")
    t0 = time.time()
    out = impl.kernel_fn(data); torch.cuda.synchronize()
    dt = time.time() - t0
    raw = ref.collect(data, out); ok, msg = ref.check_implementation(data, raw)
    print(sd, "PASS" if ok else "FAIL", f"{dt*1e3:.1f} ms", msg[:50], [int(x) for x in data["seq_lens"][:4]], flush=True)
