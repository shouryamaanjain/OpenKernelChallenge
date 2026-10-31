# per-role epilogue stage clocks from wqxptest DUMPTL files (WQXFLAGS=-DWQX_ECLK, TL=1)
import sys, torch
for f in sys.argv[1:]:
    d = torch.load(f); dd = d["dd"]; tag = d["tag"]
    S = int(tag.split(",S")[1].split(")")[0]); P = S // 2
    G = dd.shape[0]
    ks = torch.arange(G) % S; pme = ks // 2; c = ks % 2
    reader = pme == (c % P)
    names = ["clwait", "sends", "rcv+adds", "LL", "tile+bar", "store+clbar", "total"]
    for role, msk in (("reader", reader), ("writer", ~reader)):
        sub = dd[msk]
        med = [float(sub[:, 8 + i].median()) for i in range(7)]
        print(f"{tag} {role:6s} n={int(msk.sum())}: " + " | ".join(f"{n} {v:.0f}" for n, v in zip(names, med)),
              f"| loopend {float(sub[:, 2].median()):.2f} recvd {float(sub[:, 4].median()):.2f} end {float(sub[:, 6].median()):.2f}")
