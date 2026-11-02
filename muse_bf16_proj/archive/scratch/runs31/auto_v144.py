# Suggest v144 edits from tonight's H200 tuner logs: for every bucket, the pick, and every candidate NOT in the base
# build's CANDS that the H200 tuner ranked against the base candidates (round 1 for all, round 2 for the top 5).
# A new candidate is suggested (--add) when it is the run's pick, or its round-2 time beats the best base candidate's
# round-2 time by >= MARGIN us (default 0.2); without a round-2 pair, round 1 must beat by >= 2 * MARGIN.
#   python3 scratch/runs31/auto_v144.py scratch/runs31/sub_v143mxs.py scratch/runs31/exp_struct_chk.txt [more logs]
import ast, os, re, sys
MARGIN = float(os.environ.get('MARGIN', '0.2'))
base_src = open(sys.argv[1]).read()
k0 = base_src.index("\nCANDS = {"); e0 = base_src.index("\n}\n", k0)
base = ast.literal_eval(base_src[k0 + len("\nCANDS = "):e0 + 2])
adds = []
for log in sys.argv[2:]:
    txt = open(log, errors='ignore').read()
    print(f"== {log}: {txt.splitlines()[0][:100]}")
    for line in txt.splitlines():
        g = re.match(r"\[tune\] (\w+) m=(\d+): (.*) -> (\(.*\))\s*$", line.strip())
        if not g: continue
        layer, b, body, pick = g.group(1), int(g.group(2)), g.group(3), ast.literal_eval(g.group(4))
        first = body.split(' | 2nd:')[0]
        t1 = []
        for c, v in re.findall(r"(\('[a-z0-9]+', [^|]*?\)) ([0-9.]+)(?: \||$)", first):
            try: t1.append((ast.literal_eval(c), float(v)))
            except Exception: pass
        if not t1: continue
        sec = re.search(r"2nd: ([0-9. ]+)", body)
        t2 = {}
        if sec:
            top = sorted(range(len(t1)), key=lambda i: t1[i][1])[:5]
            for j, v in zip(top, sec.group(1).split()): t2[t1[j][0]] = float(v)
        bs = set(base.get((layer, b), []))
        new = [(c, v) for c, v in t1 if c not in bs]
        if not new: continue
        bb1 = min((v for c, v in t1 if c in bs), default=float('nan'))
        bb2 = min((v for c, v in t2.items() if c in bs), default=float('nan'))
        out = []
        for c, v in sorted(new, key=lambda cv: cv[1]):
            d1 = v - bb1; d2 = t2[c] - bb2 if c in t2 and bb2 == bb2 else None
            win = c == pick or (d2 is not None and d2 <= -MARGIN) or (d2 is None and d1 <= -2 * MARGIN)
            out.append(f"{c} r1 {d1:+.2f}" + (f" r2 {d2:+.2f}" if d2 is not None else '') + (' PICK' if c == pick else '') + (' <-- ADD' if win else ''))
            if win: adds.append(f'--add "{layer}:{b}:{c!r}"')
        print(f"{layer} m={b}: pick {pick} {'(NEW)' if pick not in bs else '(base)'}; base best r1 {bb1:.2f} r2 {bb2:.2f}")
        for o in out[:6]: print('   ', o)
print('\nsuggested:', ' '.join(dict.fromkeys(adds)) if adds else '(none)')
