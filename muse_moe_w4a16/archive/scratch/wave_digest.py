"""Digest of H200 wave results: for each tag in scratch_jobs.txt submitted after a given HH:MM (UTC, today), print the
judge per-shape table (scored / check runs) and the key lines of lab logs (A/B tables, xlab totals, useg budgets,
IT2 classes, start-up / end stamps). usage: python3 scratch/wave_digest.py [since HH:MM] [tag ...]"""
import glob, json, os, re, subprocess, sys

ROOT = "/home/ubuntu/okc-work/muse_moe_w4a16"
since = sys.argv[1] if len(sys.argv) > 1 and re.match(r"^\d\d:\d\d$", sys.argv[1]) else "00:00"
only = set(a for a in sys.argv[1:] if not re.match(r"^\d\d:\d\d$", a))
jobs = []
for line in open(f"{ROOT}/scratch_jobs.txt"):
    m = re.match(r"(\S+) (\S+) \((\w+) (\S+)\) submitted (\d\d:\d\d)", line)
    if m and m.group(5) >= since and m.group(2) != "None":
        tag, jid, kind, path = m.group(1), m.group(2), m.group(3), m.group(4)
        if not only or tag in only:
            jobs.append((tag, jid, kind, path))
KEYS = re.compile(r"^(lab |sum |xlab |  A/B|A/B|key |i2|ita |ta|smw|.* phases:|.*B by class|.*useg .* phase|.*per-CTA budget|"
                  r".*boundary time|.*dbg |.*dbg2 |.*items \d+ mean|.*aggbw|.*itemkinds|.*ev  )")
for tag, jid, kind, path in jobs:
    st = f"{ROOT}/profiles/{tag}_status.json"
    print(f"===== {tag} {jid} ({kind} {path})")
    if os.path.exists(st):
        r = subprocess.run(["python3", f"{ROOT}/tools/runsum.py", st], capture_output=True, text=True)
        print(r.stdout.strip()[:2500])
    else:
        print("  (no status yet)")
    logs = sorted(glob.glob(f"{ROOT}/profiles/{os.path.splitext(os.path.basename(path))[0]}.{jid}.log"))
    for lg in logs:
        seen = set()
        for ln in open(lg, errors="replace"):
            ln = ln.rstrip()
            if KEYS.match(ln) and ln not in seen:
                seen.add(ln)
                print("  " + ln[:420])
