import json, sys, os
from transformers import AutoTokenizer
from safetensors import safe_open
tok = AutoTokenizer.from_pretrained("/nvme/muse")
D = "/work/serving/research/b117/ab-cand/"
def load(n):
    out = {}
    p = D + n + ".jsonl"
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l); out.setdefault(r["turn"], []).append(r)
    return out
runs = {k: load(k) for k in ("on", "off", "onlp", "offlp")}
def ref(t):
    c, u = t.split("/")
    with safe_open(f"/nvme/records/fresh1/{c}/{u}/record.safetensors", "np") as f:
        return f.get_tensor("output_ids").tolist()
def fd(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
for t in sorted(set().union(*[set(r) for r in runs.values()])):
    arms = {"rec": ref(t)}
    for k, v in runs.items():
        for n, r in enumerate(v.get(t, [])):
            arms[k + (str(n) if n else "")] = r["output_ids"]
    names = list(arms)
    print(f"=== {t}: arms {names}")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = fd(arms[names[i]], arms[names[j]])
            print(f"   {names[i]} v {names[j]}: first diff {d}")
            if d is not None:
                lo = max(0, d - 12)
                print(f"      common before: {tok.decode(arms[names[i]][lo:d])!r}")
                print(f"      {names[i]:>6}: {arms[names[i]][d:d+10]} {tok.decode(arms[names[i]][d:d+14])!r}")
                print(f"      {names[j]:>6}: {arms[names[j]][d:d+10]} {tok.decode(arms[names[j]][d:d+14])!r}")
    for k in ("offlp", "onlp"):
        for r in runs[k].get(t, []):
            tl = r["output_top_logprobs"]; ids = r["output_ids"]
            nt = [i for i in range(len(tl)) if tl[i][0][1] != ids[i]]
            sm = [(i, round(tl[i][0][0] - tl[i][1][0], 3)) for i in range(len(tl)) if len(tl[i]) > 1 and tl[i][0][0] - tl[i][1][0] < 0.7]
            print(f"   {k}: emitted != top-1 at {nt}; margins < 0.7 nats at {sm}")
print("special ids:", {i: tok.decode([i]) for i in (200001, 200007, 200008, 200022, 200023, 140680, 21188, 15232, 328)})
