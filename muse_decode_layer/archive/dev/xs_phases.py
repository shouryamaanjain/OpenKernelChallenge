"""Per-phase durations of the external MoE from XS stamp lines (a log file or a status JSON's log_tail):
prologue (median joined), phase A (median Aend - median joined), phase B (median Bend - median Aend),
spreads (max - min of Aend / Bend), barrier and final (last stamp).
usage: python dev/xs_phases.py file [file ...]"""
import json, re, sys
for path in sys.argv[1:]:
    txt = open(path).read()
    try:
        d = json.loads(txt)
        txt = d.get("log_tail") or json.dumps(d)
    except Exception:
        pass
    for line in txt.split("\n"):
        m = re.match(r"XS (\S+)\s+(\S+)\s+T (\d+): (.*)", line.strip())
        if not m:
            continue
        f = {}
        for part in m.group(4).split("|"):
            kv = part.strip().split(" ")
            if len(kv) == 2:
                f[kv[0]] = [float(x) for x in kv[1].split("/")]
        g = lambda k, i: f.get(k, [float("nan")] * 3)[i]
        print(f"{m.group(1):4s} {m.group(2):7s} T {m.group(3):>3s}: prologue {g('joined', 1):5.1f} (max {g('joined', 2):5.1f}) | "
              f"A {g('Aend', 1) - g('joined', 1):6.1f} (Aend spread {g('Aend', 2) - g('Aend', 0):5.1f}) | "
              f"B {g('Bend', 1) - g('Aend', 1):6.1f} (Bend spread {g('Bend', 2) - g('Bend', 0):5.1f}) | "
              f"barrier {g('barrier', 1):6.1f} final {g('final', 2):6.1f}")
