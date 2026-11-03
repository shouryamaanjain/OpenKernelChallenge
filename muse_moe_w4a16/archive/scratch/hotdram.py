"""ncu probe: DRAM bytes read by the bs-256 / bs-128 W-path kernel per routing, vs the touched experts' weight bytes.
Hot experts (> 64 tokens) run in several 64-token chunks; if a chunk's weights come from DRAM again the read bytes exceed
touched * 28.31 MB.  usage (inside the container, under the GPU lock): ncu ... python scratch/hotdram.py sub.py"""
import importlib.util, json, os, sys
import torch
sys.path.insert(0, "/work/muse_moe_w4a16")
ref = __import__("reference")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


m = load(os.path.abspath(sys.argv[1]), "sub")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = m.prepare(w)
torch.cuda.synchronize()
cases = [(256, 1003), (256, 1004), (256, 1000), (256, 1001), (128, 1003), (128, 1004), (128, 1000)]
info = []
for bs, seed in cases:
    d = ref.generate_input(bs, "ep8", seed, device="cuda")
    ids = d["topk_ids"].long().flatten()
    c = torch.bincount(ids[ids < 32], minlength=32)
    touched = int((c > 0).sum())
    chunks = int(sum((int(v) + 63) // 64 for v in c.tolist() if v > 0))
    info.append(dict(bs=bs, seed=seed, touched=touched, chunks=chunks, top=sorted(c.tolist(), reverse=True)[:4]))
    for _ in range(2):
        out = m.kernel_fn(d, st)
    torch.cuda.synchronize()
print("HOTDRAM_INFO " + json.dumps(info), flush=True)
