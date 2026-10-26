"""routing of the TL probe's synthetic inputs (same generator order as make_tl for the shapes in TL_SHAPES)"""
import os, sys, math
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
gen = torch.Generator(device=dev).manual_seed(4321)
_gb = torch.Generator().manual_seed(5354)
mean = torch.randn((8192,), generator=_gb).to(dev)
shared = torch.randn((4, 8192), generator=_gb).to(dev)
shapes = [("d1", 1, 1), ("d16", 16, 1), ("d32", 32, 1), ("v1", 1, 8), ("v16", 16, 8), ("v32", 32, 8)]
sel = os.environ.get("TL_SHAPES", "v16s,v32s,v16f").split(",")
for lname, Bt, L in shapes:
    for layer in ("sliding", "full"):
        if f"{lname}{layer[0]}" not in sel:
            continue
        T, ctx = Bt * L, 80000
        if Bt > 1:
            u = torch.rand((Bt,), generator=gen, device=dev)
            seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))
            longest = math.ceil(ctx * 1.075)
        else:
            seq = torch.full((Bt,), ctx, dtype=torch.int64, device=dev)
            longest = ctx
        total = Bt * (longest + L)
        perm = torch.randperm(total, generator=gen, device=dev)
        uu = torch.randn((2, 64), generator=gen, device=dev)
        c2 = torch.rand((2, 1), generator=gen, device=dev)
        for at in range(0, total, 1 << 20):
            n = min(1 << 20, total - at)
            torch.randn((n, 2, 64), generator=gen, device=dev)
            torch.randn((n, 2, 64), generator=gen, device=dev)
        coef = torch.randn((T, 4), generator=gen, device=dev)
        scl = torch.ones((Bt, L, 1), device=dev)
        if 1 < L <= 8:
            scl[:, 1:] = 0.6
        scl = scl.reshape(T, 1)
        stream = (scl * (0.7 * mean + math.sqrt(0.9 / 4) * coef @ shared)
                  + (1 - 0.9 * scl * scl).sqrt() * torch.randn((T, 8192), generator=gen, device=dev))
        # routing from the stream alone (the attention's contribution is ignored: approximate)
        h = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-5)) * (1.0 + w["pre_ffn_norm"].float())
        scores, biased = ref.route(h, w)
        ids = biased.topk(8, dim=-1).indices
        pairs = torch.bincount((ids // 32).flatten(), minlength=8)
        ls = 32 * int(pairs.argmax())
        loc = ids[(ids >= ls) & (ids < ls + 32)] - ls
        cnt = sorted([c for c in torch.bincount(loc, minlength=32).tolist() if c], reverse=True)
        a = [c for c in cnt if c <= 8]
        print(f"{lname}{layer[0]} T={T}: E {len(cnt)} routes {sum(cnt)} | A {len(a)} experts {sum(a)} routes | W {len(cnt) - len(a)} | {cnt}")
