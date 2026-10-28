import sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W['qkv_gate']
u = w.contiguous().view(torch.int16).int() & 0xFFFF
hb = u >> 8; e7 = hb & 0x7F
cnt = torch.bincount(e7.flatten().cpu(), minlength=128)
win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
base = int(win.argmax())
esc = ((e7 - base) < 0) | ((e7 - base) > 7)
r, c = esc.nonzero(as_tuple=True)
KB, CL = 128, 3
starts = [(k * KB) // CL for k in range(CL + 1)]
kb = c // 64
import collections
blk = collections.Counter()
for rr, kk in zip((r // 64).tolist(), kb.tolist()):
    kp = max(i for i in range(CL) if starts[i] <= kk)
    blk[(rr, kp)] += 1
print("base", base, "escapes", int(esc.sum()), "max per CTA", max(blk.values()))
print("rg 6:", {k: v for k, v in blk.items() if k[0] == 6})
print("counts >= 32:", sorted([(k, v) for k, v in blk.items() if v >= 32])[:10])
sel = (r >= 384) & (r < 448)
print("rg6 escapes (row, col, hb):", list(zip(r[sel].tolist(), c[sel].tolist(), hb[r[sel], c[sel]].tolist()))[:40])
