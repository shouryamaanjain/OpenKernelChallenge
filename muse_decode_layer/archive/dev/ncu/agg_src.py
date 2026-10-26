# aggregate ncu source-page samples per CUDA line, grouped by enclosing function (from the cuda.cu text)
import csv, re, sys
rows = list(csv.reader(open(sys.argv[1])))
hdr = rows[2]
ix = {h: i for i, h in enumerate(hdr)}
cols = ["stall_long_sb", "stall_wait", "stall_selected", "stall_not_selected", "stall_math", "stall_barrier", "stall_no_inst",
        "stall_dispatch", "stall_short_sb", "stall_branch_resolving", "stall_sleep", "stall_membar", "stall_mio"]
lines = {}
for r in rows[3:]:
    if not r or not r[0].isdigit():
        continue
    ln = int(r[0])
    def g(c):
        v = r[ix[c]] if ix.get(c) is not None and ix[c] < len(r) else "0"
        try: return float(v.replace(",", ""))
        except: return 0.0
    lines[ln] = (r[1], g("Warp Stall Sampling (All Samples)"), {c: g(c) for c in cols}, g("Instructions Executed"))
# enclosing function of each line: last line matching a __device__/__global__ definition before it
src = {ln: t for ln, (t, *_ ) in lines.items()}
func_of, cur = {}, "?"
for ln in sorted(src):
    t = src[ln]
    m = re.match(r'\s*(?:template\s*<[^>]*>\s*)?(?:__device__|__global__)[^(]*?\b(\w+)\s*\(', t)
    if m and not t.strip().endswith(";"):
        cur = m.group(1)
    func_of[ln] = cur
tot = sum(v[1] for v in lines.values())
byf = {}
for ln, (t, s, d, ie) in lines.items():
    f = func_of[ln]
    a = byf.setdefault(f, [0.0, {c: 0.0 for c in cols}])
    a[0] += s
    for c in cols: a[1][c] += d[c]
print(f"total samples {tot:.0f}")
print("by function:")
for f, (s, d) in sorted(byf.items(), key=lambda x: -x[1][0])[:16]:
    top = sorted(d.items(), key=lambda x: -x[1])[:5]
    print(f"  {f:24s} {100*s/tot:5.1f}%  " + "  ".join(f"{c[6:]}={100*v/tot:.1f}" for c, v in top))
print("top lines:")
for ln, (t, s, d, ie) in sorted(lines.items(), key=lambda x: -x[1][1])[:int(sys.argv[2]) if len(sys.argv) > 2 else 40]:
    top = sorted(d.items(), key=lambda x: -x[1])[:3]
    print(f"  {ln:5d} {100*s/tot:5.1f}% [{func_of[ln][:14]:14s}] " + " ".join(f"{c[6:]}={100*v/tot:.1f}" for c, v in top) + f" | {t.strip()[:90]}")
