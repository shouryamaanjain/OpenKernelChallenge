# escape statistics for wqx records (unpooler / pooler / qkv): per warp (16-row strip x K rank) counts, per k-block hits
import sys, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
W = ref.generate_weights(ref.WEIGHTS_SEED)
for layer, S in (("unpooler", 2), ("pooler", 4), ("qkv_gate", 7)):
    w = W[layer]
    cn = sub.compress_nat(w.contiguous())
    rows, cols = cn["rows"].cpu(), cn["cols"].cpu()
    N, K = w.shape; KB = K // 64
    st = [(r * KB) // S for r in range(S + 1)]
    kb = cols // 64
    ks = torch.searchsorted(torch.tensor(st), kb, right=True) - 1
    warp = (rows // 16) * S + ks
    cnt = torch.bincount(warp, minlength=(N // 16) * S)
    # warp-k-block events: distinct (warp, kb) pairs with >= 1 escape
    ev = torch.unique(warp * 1000 + kb).numel()
    print(f"{layer}: base {cn['base']} escapes {rows.numel()} ({rows.numel() / w.numel():.2e}); per warp mean {cnt.float().mean():.2f} max {int(cnt.max())}; "
          f"warp-kblock events {ev} = {ev / ((N // 16) * KB):.3f} of all warp k-blocks")
    e7 = (w.contiguous().view(torch.int16).to(torch.int32) >> 8) & 0x7F
    h = torch.bincount(e7.flatten().cpu(), minlength=128)
    print("   e7 histogram around base:", {i: int(h[i]) for i in range(cn['base'] - 3, cn['base'] + 11)})
# per-lane record counts (wqx warps: 16-row strip x K rank; lane from the natural layout)
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m128b')
import wqx_host as xh
for layer, S in (("unpooler", 2), ("pooler", 4), ("qkv_gate", 7), ("pooler", 2)):
    w = W[layer]
    cn = sub.compress_nat(w.contiguous())
    rows, cols = cn["rows"].cpu(), cn["cols"].cpu()
    N, K = w.shape; KB = K // 64
    st = [(r * KB) // S for r in range(S + 1)]
    ks = torch.searchsorted(torch.tensor(st), cols // 64, right=True) - 1
    lane, _ = xh._nat_lane_elem(rows, cols)
    key = ((rows // 16) * S + ks) * 32 + lane
    c = torch.bincount(key)
    h = torch.bincount(c[c > 0])
    print(f"{layer} S={S}: per-lane record count histogram (count: lanes) {dict((i, int(v)) for i, v in enumerate(h) if v > 0)}")
