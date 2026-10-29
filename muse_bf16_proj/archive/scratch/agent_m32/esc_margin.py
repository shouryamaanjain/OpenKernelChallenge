# worst-case escape counts per warp-sized block (16 rows x KR columns) over weight seeds, vs the record limits
# (rd VE: 16 per warp; wq linked records: 32 per warp; xq: 31)
import sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
seeds = [int(s) for s in sys.argv[1].split(',')]
for seed in seeds:
    W = ref.generate_weights(seed)
    row = []
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        w = W[name]
        u = w.contiguous().view(torch.int16).int() & 0xFFFF
        e7 = (u >> 8) & 0x7F
        cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
        win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
        base = int(win.argmax())
        esc = ((e7 - base < 0) | (e7 - base > 7)).float()
        N, K = esc.shape
        rate = float(esc.mean())
        out = [f"{name} rate {rate:.2e}"]
        for kr in (128, 512, 1024, 2048):
            if kr > K: continue
            blk = esc.view(N // 16, 16, K // kr, kr).sum(dim=(1, 3))
            out.append(f"16x{kr} max {int(blk.max())}")
        row.append(" ".join(out))
    print(f"seed {seed}: " + " | ".join(row), flush=True)
