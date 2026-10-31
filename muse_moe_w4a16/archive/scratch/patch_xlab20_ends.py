p='/work/muse_moe_w4a16/sub_xlab20.py'
s=open(p).read()
anchor = '''    v = sorted(tot.values())
    if v:
        print(f"    wg0 per-CTA boundary time (wait1 + epi + gap): med {v[len(v) // 2]:.1f} max {v[-1]:.1f} us", flush=True)


_XLAB_SC = {}'''
assert s.count(anchor) == 1, s.count(anchor)
add = '''    v = sorted(tot.values())
    if v:
        print(f"    wg0 per-CTA boundary time (wait1 + epi + gap): med {v[len(v) // 2]:.1f} max {v[-1]:.1f} us", flush=True)
    # which CTAs end each phase last, and why: per CTA (warpgroup 0) its phase end, stage time, boundary time, segments
    try:
        for pb in (0, 1):
            per = {}
            for r in rows:
                if r[1] != 0 or r[3] != pb or r[9] != r[9]:
                    continue
                e = r[13] + (r[8] if r[8] == r[8] else 0) + r[9] * r[5] + (r[10] if r[10] == r[10] else 0)
                q = per.setdefault(r[0], [0.0, 0.0, 0.0, 0, 0, 0])  # end, stage sum, boundary sum, segs, splits, max ntt
                q[0] = max(q[0], e)
                q[1] += r[9] * r[5]
                q[2] += sum(x for x in (r[8], r[10], r[11], r[12]) if x == x)
                q[3] += 1
                q[4] += r[6]
                q[5] = max(q[5], r[4])
            if len(per) < 8:
                continue
            ends = sorted(q[0] for q in per.values())
            n_ = len(ends)

            def corr(a, b):
                ma, mb = sum(a) / len(a), sum(b) / len(b)
                va = sum((x - ma) ** 2 for x in a) ** 0.5
                vb = sum((y - mb) ** 2 for y in b) ** 0.5
                return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) if va > 0 and vb > 0 else float("nan")
            cs = list(per.keys())
            E = [per[c][0] for c in cs]
            print(f"    phase {'AB'[pb]} wg0 end spread: min {ends[0]:.1f} med {ends[n_ // 2]:.1f} p90 {ends[int(n_ * 0.9)]:.1f} "
                  f"max {ends[-1]:.1f} us | corr(end, stage sum) {corr(E, [per[c][1] for c in cs]):.2f} "
                  f"corr(end, boundary sum) {corr(E, [per[c][2] for c in cs]):.2f} corr(end, segs) "
                  f"{corr(E, [float(per[c][3]) for c in cs]):.2f}", flush=True)
            late = sorted(cs, key=lambda c: -per[c][0])[:5]
            print(f"    phase {'AB'[pb]} latest: " + " ".join(
                f"c{c}:{per[c][0]:.1f}(st {per[c][1]:.1f} bd {per[c][2]:.1f} sg {per[c][3]} sp {per[c][4]} N{8 * per[c][5]})"
                for c in late) + f" | median CTA st {sorted(per[c][1] for c in cs)[n_ // 2]:.1f} bd "
                f"{sorted(per[c][2] for c in cs)[n_ // 2]:.1f}", flush=True)
    except Exception as ex:  # diagnostics only
        print(f"    (per-CTA end analysis failed: {ex!r})", flush=True)


_XLAB_SC = {}'''
s=s.replace(anchor, add)
open(p,'w').write(s)
import ast; ast.parse(s); print("ok")
