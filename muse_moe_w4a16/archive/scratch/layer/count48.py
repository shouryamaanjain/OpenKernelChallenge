"""Count the layer's own-kernel launches during prepare() and during one kernel_fn call per case (CUPTI via
torch.profiler), so compute-sanitizer can skip prepare's launches (--launch-skip). usage: python count48.py"""
import importlib.util, json, os, re, sys
import torch
from torch.profiler import profile, ProfilerActivity
LDIR = "/work/muse_decode_layer"
sys.path.insert(0, LDIR)
RX = re.compile(os.environ.get("RX", r"wgemm|bnd[0-9]|boundary|moeprep|2dg4kern|2og4kern|dg::kern|og::kern|attn|lean8|moe_kernel|moe8|2mk4kern|mk::kern|2rd|rd::|2wq4kern|wq::kern|3wqx4kern|wqx::kern|moe_fused|lfin"))
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
ref = load(f"{LDIR}/reference.py", "reference")
cases = json.load(open(f"{LDIR}/cases.json"))
LS = json.load(open("/work/muse_moe_w4a16/scratch/layer/case_ls.json"))
torch.manual_seed(0)
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
sub = load("/work/muse_moe_w4a16/scratch/layer/" + os.environ.get("SUB", "sub_final48x.py"), "layersub")
def count(prof):
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    m = [n for n in names if RX.search(n)]
    return len(m), len(names), sorted(set(m))
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    state = sub.prepare(weights); torch.cuda.synchronize()
n, tot, nm = count(prof)
print("prepare matching", n, "of", tot, "kernels;", [x[:60] for x in nm][:20], flush=True)
for key in os.environ.get("ONLY", "bench0").split(","):
    kind, i = ("test", int(key[4:])) if key.startswith("test") else ("bench", int(key[5:]))
    case = (cases["tests"] if kind == "test" else cases["benchmarks"])[i]
    data = ref.generate_input(**{**case, "seed": case.get("seed", 9000 + i), "local_start": LS[key]}, device="cuda")
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        out = sub.kernel_fn(data, state); torch.cuda.synchronize()
    n, tot, nm = count(prof)
    print(key, "kernel_fn matching", n, "of", tot, [x[:50] for x in nm], flush=True)
    del data, out; torch.cuda.empty_cache()
