# Kernel names + GPU times for one case with overrides: python whichk.py SUB CASE key=val ...
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
spec = importlib.util.spec_from_file_location("sub", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
case = {k: v for k, v in cases[int(sys.argv[2])].items() if k not in ("load", "weight", "repeats")}
for kv in sys.argv[3:]:
    k, v = kv.split("=")
    case[k] = int(v) if v.isdigit() else v
data = ref.generate_input(**case, device="cuda")
for _ in range(3): m.kernel_fn(data)
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(5): m.kernel_fn(data)
    torch.cuda.synchronize()
for e in prof.key_averages():
    if e.device_type.name == "CUDA" or "kernel" in e.key:
        print(f"{e.key[:110]:110s} {getattr(e, "device_time_total", 0) / max(1, e.count):9.2f} us x{e.count}")
