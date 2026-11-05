"""parse an nsys sqlite export: per scored case (NVTX TL_ range), per graph replay (cudaGraphLaunch correlationId),
kernel start/end relative to the replay's first kernel start; medians over replays."""
import sqlite3, sys, statistics as S
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id, value from StringIds"))
gl = [nid for nid, v in names.items() if v.startswith("cudaGraphLaunch")]
launches = db.execute(f"select start, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where nameId in ({','.join(map(str, gl))}) order by start").fetchall()
nv = db.execute("select start, end, text from NVTX_EVENTS where text like 'TL_%'").fetchall()
for cs, ce, tag in nv:
    cids = [c for s, c in launches if cs <= s <= ce]
    per = []
    for c in cids:
        ks = db.execute("select start, end, demangledName, gridX, blockX from CUPTI_ACTIVITY_KIND_KERNEL where correlationId = ? order by start", (c,)).fetchall()
        if ks: per.append(ks)
    if not per: continue
    n = S.mode(len(p) for p in per)
    per = [p for p in per if len(p) == n]
    print(f"== {tag[3:]}: {len(per)} replays, {n} kernels; first start -> last end median "
          f"{S.median((max(x[1] for x in p) - p[0][0]) / 1e3 for p in per):.2f} us")
    prev_end = None
    for j in range(n):
        st_ = S.median((p[j][0] - p[0][0]) / 1e3 for p in per)
        en_ = S.median((p[j][1] - p[0][0]) / 1e3 for p in per)
        nm = names.get(per[0][j][2], "?")
        nm = nm.replace("void ", "").replace("(anonymous namespace)::", "")[:64]
        print(f"  {j:2d} start {st_:7.2f} end {en_:7.2f} dur {en_ - st_:6.2f}  +end {en_ - (prev_end if prev_end is not None else 0):6.2f}  grid {per[0][j][3]:4d}x{per[0][j][4]:4d}  {nm}")
        prev_end = en_
