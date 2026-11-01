"""Per-shape kernel table from TL / TLW lines (an okc job id, or a text file): critical-path increments cold (TL), warm (TLW)
and their difference (cold cost). usage: python dev/tl_table.py JOB_ID|file.txt"""
import json, re, subprocess, sys
src = sys.argv[1]
try:
    txt = open(src).read()
except OSError:
    d = json.loads(subprocess.run(["okc", "status", src, "--json"], capture_output=True, text=True, timeout=60).stdout)
    txt = (d.get("result") or {}).get("log_tail") or ""
pat = re.compile(r"^(TLW?) (\w+)\s+(\w+)\s+span\s+([\d.]+) \| (.*)$")
rows = {}
for line in txt.split("\n"):
    m = pat.match(line.strip())
    if not m:
        continue
    kind, ld, lay, span, rest = m.groups()
    ks = []
    for part in rest.split("|"):
        part = part.strip()
        mm = re.match(r"(\S+)\s+(?:[\d.]+/)?([\d.]+)\s*\(\+([\d.]+)\)", part)
        if mm:
            ks.append((mm.group(1), float(mm.group(2)), float(mm.group(3))))
    rows.setdefault((ld, lay), {})[kind] = (float(span), ks)
for (ld, lay), v in rows.items():
    tl, tw = v.get("TL"), v.get("TLW")
    if not tl:
        continue
    endc = max(en for nm, en, inc in tl[1] if not nm.startswith("Memset"))
    endw = max(en for nm, en, inc in tw[1] if not nm.startswith("Memset")) if tw else None
    print(f"== {ld} {lay}: layer end cold {endc:.1f}" + (f" warm {endw:.1f} (cold cost {endc - endw:+.1f})" if tw else ""))
    for i, (nm, en, inc) in enumerate(tl[1]):
        w = tw[1][i][2] if tw and i < len(tw[1]) else None
        print(f"   {nm:14s} +{inc:6.1f}" + (f"  warm +{w:6.1f}  cold {inc - w:+5.1f}" if w is not None else ""))
