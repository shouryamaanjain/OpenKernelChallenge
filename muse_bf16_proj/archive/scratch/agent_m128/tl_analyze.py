# per-CTA timeline dumps (wqgtest DUMTL=prefix) -> loop-end spread by K rank, by cluster rank, by SM id group
import sys, torch
for f in sys.argv[1:]:
    d = torch.load(f)
    dd, tag = d["dd"], d["tag"]
    G = dd.shape[0]
    S = int(tag.split("S")[-1].split(")")[0])
    sm = dd[:, 5].long()
    le = dd[:, 2]; first = dd[:, 1]; end = dd[:, 6]
    print(f"== {tag}  G={G}")
    print(f"  loopend min/med/max {le.min():.2f}/{le.median():.2f}/{le.max():.2f}  first {first.min():.2f}/{first.median():.2f}/{first.max():.2f}")
    b = torch.arange(G)
    for r in range(min(S, 8)):
        m = (b % S) == r if S % 2 == 0 else None
        if m is None: break
        print(f"  K rank {r}: loopend med {le[m].median():.2f} max {le[m].max():.2f}  first med {first[m].median():.2f}")
    # SM groups of 12 (rough GPC proxy)
    grp = sm // 12
    line = []
    for gi in sorted(set(grp.tolist())):
        m = grp == gi
        line.append(f"{gi*12}-{gi*12+11}: {le[m].median():.1f}")
    print("  loopend median by smid/12: " + " | ".join(line))
    # late CTAs
    idx = torch.argsort(le, descending=True)[:8]
    print("  latest CTAs (b, smid, first, loopend):", [(int(i), int(sm[i]), round(float(first[i]), 2), round(float(le[i]), 2)) for i in idx])
