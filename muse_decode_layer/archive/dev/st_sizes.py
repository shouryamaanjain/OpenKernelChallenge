import sys, torch
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
L = load_module(sys.argv[1], "lay")
st = L.prepare(ref.generate_weights(ref.WEIGHTS_SEED, device="cuda"))
tot, rows = 0, []
for k, v in st.items():
    if torch.is_tensor(v) and v.is_cuda and 0 < v.numel() * v.element_size() <= (2 << 20):
        b = v.numel() * v.element_size(); tot += b; rows.append((b, k))
for k in ("ws_acc", "ws0"):
    b = st[k].numel() * st[k].element_size(); print("big", k, b)
print("small total", tot, "count", len(rows))
for b, k in sorted(rows, reverse=True)[:25]: print(f"{b:10d} {k}")
