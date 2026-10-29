"""print AB / routes / ST lines of a finished okc job: abres.py job [filter]"""
import json, subprocess, sys
j = sys.argv[1]
flt = sys.argv[2] if len(sys.argv) > 2 else None
d = json.loads(subprocess.run(["okc", "status", j, "--json"], capture_output=True, text=True, timeout=60).stdout)
r = d.get("result") or {}
print(j, d.get("status"), "passed", r.get("passed"), "error", r.get("error"))
lt = r.get("log_tail") or ""
for l in lt.split("\n"):
    if (l.startswith("AB") or l.startswith("ST ") or "failed" in l) and (flt is None or flt in l):
        print(l)
