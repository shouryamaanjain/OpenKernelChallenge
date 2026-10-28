"""Print the attention launch's integer arguments for the scored T <= 8 shapes (d1 s/f, v1 s/f, judge-like inputs)."""
import os, sys, json, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
real = L._attn_mod()
class P:
    def attn_run(self, *a):
        ints = [x for x in a if isinstance(x, (int, float))]
        print("attn_run ints:", ints, "pt_prefetch bits:", [b for b in range(27) if (int(ints[-2]) >> b) & 1], flush=True)
        return real.attn_run(*a)
L._attn_mod = lambda: P()
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
for c in cases:
    if c["batch"] * c.get("q_len", 1) > 8:
        continue
    data = H.gen(ref, c, w, seed=c["seed"])
    print(c["load"], c["layer"], end=": ")
    L.kernel_fn(data, st)
    torch.cuda.synchronize()
