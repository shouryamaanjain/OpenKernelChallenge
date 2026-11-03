"""Print a finished lab's result lines from profiles/<tag>_status.json (log_tail), filtered to the tables.
usage: python3 scratch/labtail.py tag [n_lines]"""
import json, sys
tag = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 80
d = json.load(open(f"/home/ubuntu/okc-work/muse_moe_w4a16/profiles/{tag}_status.json"))
r = d.get("result") or {}
print({"status": d.get("status"), "passed": r.get("passed"), "score_us": r.get("score_us"), "speedup": r.get("speedup"), "id": d.get("id")})
lt = r.get("log_tail") or d.get("log_tail") or ""
lines = [l for l in lt.splitlines() if l.strip()]
for l in lines[-n:]:
    print(l[:220])
