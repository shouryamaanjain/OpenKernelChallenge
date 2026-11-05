# usage: python3 nbsum.py <tag> [ref_tag=f56]
import re, sys, statistics as st
D = "/home/ubuntu/okc-work/muse_attention_decode/scratch/layernb/"
def load(f):
    d = {}
    try:
        for line in open(D + f):
            m = re.match(r"bs\s+(\d+)\s+(\w+)\s+q_len\s+(\d+)\s+ctx\s+(\d+): T\s+(\d+) ours\s+([\d.]+) us\s+sglang\s+([\d.]+) us\s+speedup\s+([\d.]+)\s+check (\w+)", line.strip())
            if m:
                bs, lay, ql, ctx, T, ours, sg, sp, ok = m.groups()
                d[(int(bs), lay, int(ql), int(ctx))] = (int(T), float(ours), float(sg), float(sp), ok)
    except FileNotFoundError:
        pass
    return d
t = sys.argv[1]; r = sys.argv[2] if len(sys.argv) > 2 else "f56"
for part in ("nb80", "nbo"):
    a = load(f"{part}_{r}.txt"); b = load(f"{part}_{t}.txt")
    bad = [k for k in b if b[k][4] != "ok"]
    print(f"{part}: rows {len(b)}, not ok {len(bad)} {bad[:5]}")
    keys = sorted(set(a) & set(b)); groups = {"T<=8": [], "T9-16": [], "T17-32": [], "T>32": []}
    for k in keys:
        T = b[k][0]; rr = a[k][1] / b[k][1] - 1
        groups["T<=8" if T <= 8 else "T9-16" if T <= 16 else "T17-32" if T <= 32 else "T>32"].append(rr)
    print("  vs", r, "median change:", {g: f"{100 * st.median(v):+.2f}% (n {len(v)})" for g, v in groups.items() if v})
    print("  lowest speedups:", sorted((b[k][3], k) for k in b)[:3])
