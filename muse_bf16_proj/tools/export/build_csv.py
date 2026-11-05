#!/usr/bin/env python3
"""Build results/submissions.csv for muse_bf16_proj: every judge run (submit and check) found in the API job
records (JOBQ dir of GET /jobs/{id} JSON) and in local records; job -> file from launcher logs, profile names,
*.submit.json files and RESEARCH.md mentions. Also prints the milestone list (scored runs that set a new best).
usage: build_csv.py PROJ JOBQ OUT_CSV OUT_MILESTONES_JSON"""
import os, re, json, sys, glob, csv, datetime
proj, jobq, out_csv, out_ms = sys.argv[1:5]
api = {}
for f in glob.glob(os.path.join(jobq, "*.json")):
    try: d = json.load(open(f))
    except Exception: continue
    if d.get("board") == "muse_bf16_proj" and d.get("team") in (None, "shouryamaanjain"): api[d["id"]] = d
name = {}      # job -> (path, source)
kind_local = {}
def setn(j, p, src):
    if j not in name or name[j][1] in ("research", "profile-bare", "profile-name"): name[j] = (p, src)
pat_launch = re.compile(r"launched (submit|check) (\S+) -> job '([a-f0-9]{16})'")
pat_named = re.compile(r"\b((?:check|submit)_[A-Za-z0-9_]+|[A-Za-z0-9_]+_s)\s*\{\s*\"job_id\":\s*\"([a-f0-9]{16})\"")
for root, dirs, files in os.walk(proj):
    if "/export" in root or "__pycache__" in root: continue
    for fn in files:
        p = os.path.join(root, fn)
        rel = os.path.relpath(p, proj)
        m = re.match(r"^(.+)\.([a-f0-9]{16})\.(txt|json|log)$", fn)
        if m and "profiles" in root:
            sub = None
            if fn.endswith(".txt"):
                try:
                    for line in open(p, errors="ignore").read(800).split("\n")[:4]:
                        if line.startswith("submission"): sub = line.split(None, 1)[1].strip()
                except Exception: pass
            if sub and sub.startswith(proj.rstrip("/") + "/"): sub = os.path.relpath(sub, proj)
            elif sub and not sub.startswith("/"): sub = os.path.relpath(os.path.join(root, "..", sub), proj)
            if sub and os.path.isabs(sub): sub = None
            if sub: name[m.group(2)] = (sub, "profile")
            elif m.group(2) not in name or name[m.group(2)][1] in ("research", "profile-bare"): name[m.group(2)] = (m.group(1) + ".py", "profile-name")
        elif re.match(r"^[a-f0-9]{16}\.(txt|json|log)$", fn) and "profiles" in root: setn(fn[:16], "(unnamed)", "profile-bare")
        if fn.endswith((".log", ".out", ".txt", ".sh")) and os.path.getsize(p) < 3_000_000:
            try: t = open(p, errors="ignore").read()
            except Exception: continue
            for k, path, j in pat_launch.findall(t):
                setn(j, path, "launch"); kind_local[j] = k
            for nm, j in pat_named.findall(t): setn(j, nm, "named")
        if fn.endswith(".submit.json") or (fn.endswith(".json") and os.path.getsize(p) < 2000):
            try: d = json.load(open(p))
            except Exception: continue
            if isinstance(d, dict) and d.get("problem") == "muse_bf16_proj" and isinstance(d.get("job_id"), str):
                setn(d["job_id"], fn.replace(".submit.json", "").replace(".json", ""), "submit.json")
# session transcripts: launcher lines and okc run profile headers (extracted to text files by the caller)
for fn_, rx_ in (("/tmp/claude-1000/tr_launch.txt", re.compile(r"launched (submit|check) (\S+) -> job '([a-f0-9]{16})'")),
                 ("/tmp/claude-1000/tr_okcrun.txt", re.compile(r"okc run ([a-f0-9]{16}) on muse_bf16_proj\s+submission\s+(\S+)"))):
    if not os.path.exists(fn_): continue
    for line in open(fn_):
        m = rx_.search(line)
        if not m: continue
        if m.lastindex == 3: k_, path_, j_ = m.groups()
        else: j_, path_ = m.groups()
        path_ = re.sub(r"^/(home/ubuntu/okc-work|work)/muse_bf16_proj/", "", path_)
        if path_.startswith("/"): continue          # outside our project (e.g. other teams' public profiles)
        setn(j_, path_, "transcript")
# RESEARCH.md mentions: the token right before a job id (full or 8-char prefix)
res = open(os.path.join(proj, "RESEARCH.md"), errors="ignore").read()
for j in list(api):
    if j in name and name[j][1] not in ("profile-bare",): continue
    for pref in (j, j[:8]):
        i = res.find(pref)
        if i >= 0:
            ctx = res[max(0, i - 80): i]
            ms = re.findall(r"\b((?:sub_)?(?:v\d+\w*|exp\w+|probe\w*|final\w*|m32diag|pring|wqc\d*|check_\w+))\b", ctx)
            if ms: setn(j, ms[-1], "research"); break
rows = []
for j, d in api.items():
    r = d.get("result") or {}
    mode = {"run": "submit", "check": "check"}.get(d.get("mode"), d.get("mode") or kind_local.get(j, "?"))
    t = d.get("created_at")
    utc = datetime.datetime.fromtimestamp(float(t), datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if t not in (None, "None") else ""
    sp = r.get("speedup"); sp = f"{float(sp):.4f}" if sp not in (None, "None") else ""
    passed = r.get("passed"); passed = "" if passed is None else str(bool(passed)).lower()
    wd = bool(d.get("withdrawn"))
    status = r.get("status") or d.get("status")
    note = []
    if d.get("duplicate_of") not in (None, "None"): note.append(f"duplicate of {d['duplicate_of']}")
    if status not in ("ok", "done", None): note.append(f"status {status}")
    if r.get("error"): note.append("error: " + str(r.get("error"))[:80].replace("\n", " "))
    nm = name.get(j, ("", ""))[0] or "(not recorded)"
    if nm == "(unnamed)": nm = "(not recorded)"
    rows.append(dict(job_id=j, kind=mode, file=nm, utc_time=utc, speedup=sp, passed=passed, withdrawn=str(wd).lower(), note="; ".join(note)))
rows.sort(key=lambda x: x["utc_time"])
# milestones: scored (submit) runs that set a new best speedup (passed, not duplicates)
best, ms = 0.0, []
for x in rows:
    if x["kind"] == "submit" and x["passed"] == "true" and x["speedup"] and "duplicate" not in x["note"]:
        s = float(x["speedup"])
        if s > best: best = s; ms.append(x)
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["job_id", "kind", "file", "utc_time", "speedup", "passed", "withdrawn", "note"], lineterminator="\n")
    w.writeheader(); w.writerows(rows)
json.dump(ms, open(out_ms, "w"), indent=1)
import collections
print(len(rows), "runs;", collections.Counter(x["kind"] for x in rows), "; unnamed:", sum(1 for x in rows if not x["file"] or x["file"] == "(unnamed)"))
print("milestones:", len(ms))
for x in ms: print(" ", x["utc_time"], x["job_id"], x["speedup"], x["file"], x["withdrawn"])
