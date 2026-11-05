import os, sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
os.environ["MUSE_M8P"] = "0"
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("ncl", "/work/muse_bf16_proj/scratch/m8probe/sub_m8p.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
data = L._m8p_data("d1s", "cuda")
ids = L.kernel_fn(data, st)[2]; torch.cuda.synchronize()
ls = 32 * int(torch.bincount((ids.long() // 32).flatten(), minlength=8).argmax().item())
data["local_start"].fill_(ls)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for _ in range(4):
    flush.sum(); L.kernel_fn(data, st); torch.cuda.synchronize()
print("done", flush=True)
