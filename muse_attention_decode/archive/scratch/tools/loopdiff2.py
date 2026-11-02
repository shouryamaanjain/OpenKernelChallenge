# Compare the common (unmasked) path of two consumer loops: from the first HMNMX2 to the loop's back branch
import sys, re, subprocess, difflib, collections
exec(open('/tmp/loopdiff.py').read().split("b1 = body")[0])
def tailpart(b):
    i = next(k for k, (a, t) in enumerate(b) if t.startswith("HMNMX2") or " HMNMX2" in t)
    return b[i - 30:]
b1 = tailpart(body(sys.argv[2], int(sys.argv[3], 16))); b2 = tailpart(body(sys.argv[4], int(sys.argv[5], 16)))
n1 = [norm(t) for _, t in b1]; n2 = [norm(t) for _, t in b2]
print("lens", len(n1), len(n2), "sim", round(difflib.SequenceMatcher(None, n1, n2).ratio(), 3))
op = lambda t: re.split(r"[ .]", re.sub(r"^@!?U?P\w+\s+", "", t.strip()))[0]
c1 = collections.Counter(op(t) for _, t in b1); c2 = collections.Counter(op(t) for _, t in b2)
keys = sorted(set(c1) | set(c2), key=lambda k: -(c1[k] + c2[k]))
print(" ".join(f"{k}:{c1[k]}/{c2[k]}" for k in keys if c1[k] != c2[k]))
