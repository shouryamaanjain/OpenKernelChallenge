"""b119: in one recording of lookup_client.py, every chat-route request (H1, H2, with "twin") must have the same reply
as its /generate twin; also V3 (never-occurring stop string) against V3n.
    python3 twins.py REC.json [TAG]"""
import json
import sys

d = json.load(open(sys.argv[1]))
tag = sys.argv[2] if len(sys.argv) > 2 else ""
reqs = {q["name"]: q for c in d["calls"] for q in c["reqs"]}
errors = [c for c in d["calls"] if c.get("error")]
for c in errors:
    print(f"{tag} {'+'.join(c['names'])}: request failed: {c['error'][:300]}")
pairs = [(n, q["twin"]) for n, q in reqs.items() if q.get("twin")] + [("V3", "V3n")]
for a, b in pairs:
    if a not in reqs or b not in reqs:
        print(f"{tag} {a} vs {b}: missing ({'no ' + a if a not in reqs else 'no ' + b})")
        continue
    x, y = reqs[a]["output_ids"], reqs[b]["output_ids"]
    k = next((i for i, (s, t) in enumerate(zip(x, y)) if s != t), None)
    same = x == y and len(x) > 0
    print(f"{tag} {a} vs {b}: {'EQUAL' if same else 'DIFFER'} ({len(x)} / {len(y)} tokens"
          + (f", first difference at {k}" if k is not None else "") + ")")
