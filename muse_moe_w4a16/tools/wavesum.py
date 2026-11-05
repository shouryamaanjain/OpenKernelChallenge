"""Print the key lines of tonight's H200 labs: D1K paired table (lab162), judge per-shape results of every run, xlab
totals and stamp summaries. usage: python tools/wavesum.py tag1 [tag2 ...] (tags as in profiles/<tag>_status.json)"""
import glob, json, os, sys

ROOT = "/home/ubuntu/okc-work/muse_moe_w4a16"
KEYS = ("d1lab", "xlab total", "sum xlab", "end spread", "A->B", "B latest", "wg0 per-CTA budget", "failed", "Error",
        "Traceback", "xlab dbg", "d1tr", "sum d1 ", "sum v1 ", "sum J8 ", "sum d16 ", "sum J16 ", "sum d32n", "sum J32 ",
        "builds joined", "alab")
for tag in sys.argv[1:]:
    st = os.path.join(ROOT, "profiles", f"{tag}_status.json")
    if not os.path.exists(st):
        print(f"== {tag}: no status yet")
        continue
    d = json.load(open(st))
    jid = d.get("id") or d.get("job_id") or ""
    res = d.get("result") or {}
    print(f"== {tag} {jid} status={d.get('status')} passed={res.get('passed')} speedup={res.get('speedup')} "
          f"ci={res.get('speedup_ci')}")
    pj = sorted(glob.glob(os.path.join(ROOT, "profiles", f"*{jid}*.json"))) if jid else []
    if pj:
        try:
            dj = json.load(open(pj[0]))
            for b in dj.get("benchmarks", []):
                c = b.get("case", {})
                print(f"   {c.get('load', ''):10s} bs {c.get('bs', ''):>3}: ours {b.get('median_ns', 0) / 1e3:7.1f} us  "
                      f"base {b.get('baseline_ns', 0) / 1e3:7.1f}  ratio {b.get('paired_ratio', 0):.3f}")
        except Exception:
            pass
    logs = sorted(glob.glob(os.path.join(ROOT, "profiles", f"*{jid}*.log"))) if jid else []
    tail = res.get("log_tail") or ""
    text = open(logs[0]).read() if logs else tail
    for ln in text.splitlines():
        if any(k in ln for k in KEYS):
            print("   " + ln[:260])
