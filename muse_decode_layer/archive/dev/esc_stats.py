import sys, torch
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
mats = {"qkv": w["qkv_gate"], "o": w["o"], "pooler": w["pooler"], "unpooler": w["unpooler"], "r_hi": hi, "r_lo": lo}
for name, m in mats.items():
    u = m.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    e7 = hb & 0x7F
    zeros = int((u & 0x7FFF).eq(0).sum())
    cnt = torch.bincount(e7.flatten(), minlength=128)
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    esc = m.numel() - int(win.max())
    # per tile (128 rows x 64 k) escape count max
    N, K = m.shape
    ok = ((e7 >= base) & (e7 <= base + 7))
    t = (~ok).view(N // 128, 128, K // 64, 64).sum(dim=(1, 3))
    print(f"{name:9s} {tuple(m.shape)} base {base} escapes {esc} ({esc / m.numel():.2e}) zeros {zeros} max/tile {int(t.max())} tiles>16 {int((t > 16).sum())} tiles>32 {int((t > 32).sum())}")
