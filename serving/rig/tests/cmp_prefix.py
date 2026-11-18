import glob, os, sys, torch
a_dir, b_dir = sys.argv[1], sys.argv[2]
for kind in ("hs", "aux"):
    load = lambda d: [torch.load(p) for p in sorted(glob.glob(os.path.join(d, f"{kind}-*.pt")), key=lambda p: int(p.rsplit("-", 1)[1][:-3]))]
    a, b = load(a_dir), load(b_dir)
    whole = torch.cat(a); start = 0
    for i, y in enumerate(b):
        x = whole[start:start + y.shape[0]]; start += y.shape[0]
        same = (x.reshape(x.shape[0], -1) == y.reshape(y.shape[0], -1)).all(dim=1)
        print(f"{kind}-{i}: {y.shape[0]} rows, {int((~same).sum())} differ", "(bit-identical)" if bool(same.all()) else f"first {int((~same).nonzero()[0])}")
