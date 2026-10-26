# consumer cost attribution: python cd_run.py <impl> <case> <dbgf list>
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for dbgf in [int(x) for x in sys.argv[3].split(",")]:
    impl.DBGF = dbgf
    impl.kernel_fn(data); torch.cuda.synchronize()
    res = []
    for r in range(5):
        flush.sum(); impl.WT.zero_(); torch.cuda.synchronize()
        impl.kernel_fn(data); torch.cuda.synchronize()
        W = impl.WT.view(-1, 8).cpu(); sel = W[:, 3] > 32; w = W[sel].double()
        res.append((w[:, 3].mean().item(), w[:, 5].mean().item(), w[:, 4].mean().item()))
    nt = statistics.median(x[0] for x in res); loop = statistics.median(x[1] for x in res); fw = statistics.median(x[2] for x in res)
    print(f"dbgf {dbgf:2d}: consumer loop {loop:8.0f} clk, full wait {fw:7.0f}, busy per tile {(loop - fw) / nt:6.0f} clk", flush=True)
