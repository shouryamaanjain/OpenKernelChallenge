import sys, torch, statistics
sys.path.insert(0, "/work/muse_moe_w4a16")
import reference as ref
for dist in ("normal", "skewed"):
    for bs in (1, 8, 16, 32, 128, 256):
        R, E, MX, H = [], [], [], []
        for s in range(200):
            d = ref.generate_input(bs, "ep8", 5000 + s, dist=dist, device="cpu")
            ids = d["topk_ids"]
            loc = ids[(ids >= 0) & (ids < 32)]
            c = torch.bincount(loc, minlength=32)
            c = c[c > 0].sort(descending=True).values
            R.append(int(loc.numel())); E.append(int(c.numel())); MX.append(int(c[0]) if c.numel() else 0)
            if s < 3:
                H.append(c.tolist())
        print(f"{dist:6s} T={bs:3d}: routes med {statistics.median(R):5.0f} [{min(R)}-{max(R)}]  experts med {statistics.median(E):4.0f} [{min(E)}-{max(E)}]  max/expert med {statistics.median(MX):4.0f}  samples {H}")
