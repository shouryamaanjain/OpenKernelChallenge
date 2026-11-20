import sqlite3, sys, re
db = sqlite3.connect(f"/work/serving/rig/prof/{sys.argv[1]}.sqlite")
cols = [r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
nc = "demangledName" if "demangledName" in cols else "shortName"
rows = db.execute(f"SELECT k.start, k.end, s.value, k.gridX, k.blockX FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.{nc}=s.id ORDER BY k.start").fetchall()
t0 = rows[0][0]
def short(n):
    n = re.sub(r"\(.*", "", n); n = re.sub(r"<.*", "", n); return n[-58:]
lo, hi = float(sys.argv[2]), float(sys.argv[3])
thr = float(sys.argv[4]) if len(sys.argv) > 4 else 100
prev_end = None; agg = None
for s, e, n, gx, bx in rows:
    ms = (s - t0) / 1e6
    if ms < lo or ms > hi: continue
    d = (e - s) / 1e3
    n = short(n)
    if agg and agg[0] == n and agg[4] == gx:
        agg[1] += 1; agg[2] += d; agg[3] = e
        continue
    if agg and agg[2] >= thr:
        print(f"{agg[5]:9.2f} ms  x{agg[1]:<3d} {agg[2]:9.1f} us  g{agg[4]:<6d} {agg[0]}")
    agg = [n, 1, d, e, gx, ms]
if agg and agg[2] >= thr:
    print(f"{agg[5]:9.2f} ms  x{agg[1]:<3d} {agg[2]:9.1f} us  g{agg[4]:<6d} {agg[0]}")
