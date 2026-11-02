"""Print the 'AB ' result lines of probe jobs: python dev/ab_results.py [jobids_file] (default dev/nov1_jobids.txt;
lines '<time> <file> <job>')."""
import json, subprocess, sys
path = sys.argv[1] if len(sys.argv) > 1 else "dev/nov1_jobids.txt"
for line in open(path):
    parts = line.split()
    if len(parts) < 3:
        continue
    f, job = parts[-2], parts[-1]
    try:
        d = json.loads(subprocess.run(["okc", "status", job, "--json"], capture_output=True, text=True, timeout=60).stdout)
    except Exception as e:
        print(f, job, "status error", e); continue
    r = d.get("result") or {}
    print(f"== {f} {job} status={d.get('status')} result={r.get('status')} speedup={r.get('speedup')}")
    for l in (r.get("log_tail") or "").split("\n"):
        if l.startswith("AB speedup") or l.startswith("AB ") and "(" in l and "routes" not in l:
            print("  " + l[:200])
        elif l.startswith("TL ") or l.startswith("TLW ") or l.startswith("MB T="):
            print("  " + l[:400])
