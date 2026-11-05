"""Summarize layer_knobsweep logs: per variant, saved us vs the mean of base and nul (removes base's own noise)."""
import re, sys, statistics
for f in sys.argv[1:]:
    rows = {}
    for line in open(f):
        m = re.match(r"(\w+ \d+) (\w+) seed (\d+) base ([\d.]+) us \| (.*)", line.strip())
        if not m:
            continue
        key = (m.group(1), m.group(2))
        vals = dict((a, float(b)) for a, b in re.findall(r"(\S+) ([+-][\d.]+)", m.group(5)))
        nul = vals.get("nul", 0.0)
        for n, v in vals.items():
            if n == "nul":
                continue
            rows.setdefault(key, {}).setdefault(n, []).append(v - nul / 2)
        rows.setdefault(key, {}).setdefault("_nul", []).append(nul)
    for key, d in rows.items():
        print("%s %s  (nul vs base: %s)" % (key[0], key[1], " ".join("%+.2f" % x for x in d["_nul"])))
        for n, v in sorted(d.items(), key=lambda kv: -statistics.median(kv[1])):
            if n == "_nul":
                continue
            flag = "  <==" if statistics.median(v) >= 0.4 and min(v) > 0 else ""
            print("   %-10s median %+.2f  [%s]%s" % (n, statistics.median(v), " ".join("%+.2f" % x for x in v), flag))
