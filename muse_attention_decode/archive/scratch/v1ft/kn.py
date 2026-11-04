# kernel names per config: python kn.py SUB CASE 'NAME=VAL;...' ...
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
spec = importlib.util.spec_from_file_location("sub", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
case = {k: v for k, v in cases[int(sys.argv[2])].items() if k not in ("load", "weight", "repeats")}
data = ref.generate_input(**case, device="cuda")
from torch.profiler import profile, ProfilerActivity
for a in sys.argv[3:]:
    kv = [] if a == "-" else [x.split("=", 1) for x in a.split(";")]
    saved = {k: getattr(m, k) for k, _ in kv}
    for k, v in kv: setattr(m, k, eval(v))
    for _ in range(3): m.kernel_fn(data)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5): m.kernel_fn(data)
        torch.cuda.synchronize()
    for e in prof.key_averages():
        if e.device_type.name == "CUDA":
            nm = e.key
            i = nm.find("attn8g3_kernel<")
            print(f"{a:20s} {nm[i:i+140] if i >= 0 else nm[:100]}  {e.device_time_total / max(1, e.count):8.2f} us")
    for k, v in saved.items(): setattr(m, k, v)
