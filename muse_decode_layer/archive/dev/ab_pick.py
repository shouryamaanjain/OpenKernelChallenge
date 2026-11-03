"""Per-load variant ranking for an in-job A/B job: python dev/ab_pick.py JOB [JOB ...]
Reads the 'AB <load> <layer>: A t  V t (ratio) ...' lines from okc status, weights sliding 46 / full 16 per load, prints
each variant's per-load time ratio vs A (< 1 = faster) and the best variant per load."""
import json, re, subprocess, sys, collections
W = {"sliding": 46, "full": 16}
for job in sys.argv[1:]:
    d = json.loads(subprocess.run(["okc", "status", job, "--json"], capture_output=True, text=True, timeout=120).stdout)
    r = d.get("result") or {}
    tail = r.get("log_tail") or ""
    per = collections.defaultdict(lambda: collections.defaultdict(dict))   # load -> layer -> {variant: time}
    for l in tail.split("\n"):
        m = re.match(r"AB (\w+ +\d+) +(sliding|full) *: (.*)", l)
        if not m or "routes" in l:
            continue
        load, layer, rest = m.group(1).replace("  ", " "), m.group(2), m.group(3)
        for v, t in re.findall(r"(\w+) +([\d.]+)(?: \([\d.]+\))?", rest):
            per[load][layer][v] = float(t)
    print(f"== {job} status={d.get('status')} result={r.get('status')}")
    for load, lay in per.items():
        if not all(k in lay for k in W):
            continue
        vs = [v for v in lay["sliding"] if v in lay["full"]]
        tot = {v: sum(W[k] * lay[k][v] for k in W) for v in vs}
        a = tot.get("A")
        if not a:
            continue
        rk = sorted(((tot[v] / a, v) for v in vs), key=lambda x: x[0])
        print(f"  {load:10s} " + "  ".join(f"{v} {x:.4f}" for x, v in rk))
