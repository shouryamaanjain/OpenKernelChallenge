"""b119: substitutions in a simulated-acceptance run (every committed token is the fixed token 100): per call of
lookup_client.py --sim, the verify rows whose 7 proposed tokens are all 100 (the lookup's chain; a walk of the rig's
random drafter does not propose that), overall and after each single request's first 3 steps; replies, lengths,
finish reasons and usage of two runs side by side.
    python3 sim_steps.py ON.json ON_DRAFTS_DIR [OFF.json OFF_DRAFTS_DIR]"""
import json
import struct
import sys

import numpy as np


def read_bin(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        (k,) = struct.unpack_from("<i", data, i)
        if i + 4 + 8 * k > len(data):
            break
        out.append(np.frombuffer(data, dtype=np.int64, count=k, offset=i + 4))
        i += 4 + 8 * k
    return out


def summary(client, d, tag):
    c = json.load(open(client))
    st = read_bin(f"{d}/rank0.bin")
    tot = {"rows": 0, "fixed": 0, "late": 0, "late_fixed": 0}
    for call in c["calls"]:
        s0, s1 = call["steps"]
        if s0 is None or s1 is None:
            print(f"{tag} {'+'.join(call['names'])}: no steps ({call.get('error', '')[:150]})")
            continue
        rows = [r for s in st[s0:s1] for r in s.reshape(-1, 8)]
        fixed = sum(1 for r in rows if (r[1:] == 100).all())
        late = rows[3:] if len(call["reqs"]) == 1 else []
        late_fixed = sum(1 for r in late if (r[1:] == 100).all())
        for k, v in (("rows", len(rows)), ("fixed", fixed), ("late", len(late)), ("late_fixed", late_fixed)):
            tot[k] += v
        print(f"{tag} {'+'.join(call['names']):12s} steps {s1 - s0:3d} rows {len(rows):3d}  proposals all 100: {fixed:3d}"
              + (f"  (after the first 3 steps: {late_fixed}/{len(late)})" if late else "")
              + f"  first rows {[r[1:4].tolist() for r in rows[:3]]}")
    print(f"{tag} TOTAL rows {tot['rows']}, proposals all 100 {tot['fixed']}; single requests after their first 3 steps "
          f"{tot['late_fixed']}/{tot['late']}")
    return {q["name"]: q for call in c["calls"] for q in call["reqs"]}


on = summary(sys.argv[1], sys.argv[2], "ON ")
if len(sys.argv) > 4:
    off = summary(sys.argv[3], sys.argv[4], "OFF")
    ok = True
    for n, q in on.items():
        p = off.get(n)
        if p is None:
            print(f"{n}: missing in OFF"); ok = False
            continue
        same = (q["output_ids"] == p["output_ids"] and q.get("finish") == p.get("finish")
                and q.get("completion_tokens") == p.get("completion_tokens"))
        ok &= same
        print(f"{n}: reply {'EQUAL' if q['output_ids'] == p['output_ids'] else 'DIFFER'} ({len(q['output_ids'])}/"
              f"{len(p['output_ids'])} tokens), finish {q.get('finish')} / {p.get('finish')}, completion tokens "
              f"{q.get('completion_tokens')} / {p.get('completion_tokens')}")
    print("SIM ON vs OFF replies / lengths / finish / usage:", "ALL EQUAL" if ok else "DIFFER")
