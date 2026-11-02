# Summarize an H200 run log (scratch/runs31/<name>.txt from h200run*.sh): score + loads, then per tuned bucket the pick and
# same-run tuner comparisons of the experimental twins: BQ / BQX (code bit 24) vs the best non-BQ, BQX4 (bit 26 with BQ)
# vs BQX3, TL2 (bit 25 without BQ) vs its base, SWE (bit 37). Times are the tuner's first-round us (2nd round shown).
#   python3 scratch/runs31/summarize_run.py scratch/runs31/sub_v141s_chk.txt
import re, sys, ast
txt = open(sys.argv[1], errors='ignore').read()
print(txt.splitlines()[0])
for line in txt.splitlines():
    if line.startswith(('LOAD', 'SETUP')): print(line)
judge = {}
for line in txt.splitlines():
    m = re.match(r"SHAPE (\w+)\s+(\d+)\s+(\w+)\s+m=(\d+)\s+ours\s+([0-9.]+)", line)
    if m: judge[(m.group(3), int(m.group(4)))] = float(m.group(5))
B24, B25, B26, B37 = 1 << 24, 1 << 25, 1 << 26, 1 << 37
for line in txt.splitlines():
    m = re.match(r"\[tune\] (\w+) m=(\d+): (.*) -> (\(.*\))\s*$", line.strip())
    if not m: continue
    layer, b = m.group(1), int(m.group(2)); body = m.group(3); pick = ast.literal_eval(m.group(4))
    first = body.split(' | 2nd:')[0]
    t = {}
    for c, v in re.findall(r"(\('[a-z0-9]+', [^|]*?\)) ([0-9.]+)(?: \||$)", first):
        try: t[ast.literal_eval(c)] = float(v)
        except Exception: pass
    if not t: continue
    rd = {c: v for c, v in t.items() if c[0] == 'rd' and len(c) > 5}
    notes = []
    bq = {c: v for c, v in rd.items() if c[5] & B24}
    if bq:
        nb = {c: v for c, v in t.items() if not (c[0] == 'rd' and len(c) > 5 and c[5] & B24)}
        bb = min(bq.items(), key=lambda kv: kv[1]); bn = min(nb.items(), key=lambda kv: kv[1]) if nb else (None, float('nan'))
        notes.append(f"BQ best {bb[1]:.1f} ({'X4 ' if bb[0][5] & B26 else ''}{'SWE ' if bb[0][5] & B37 else ''}{bb[0][1:5]}) vs non-BQ {bn[1]:.1f} -> {bb[1] - bn[1]:+.1f}")
        x4 = [(c, v) for c, v in bq.items() if c[5] & B26]
        d4 = [v - bq[c[:5] + (c[5] & ~B26,)] for c, v in x4 if c[:5] + (c[5] & ~B26,) in bq]
        if d4: notes.append(f"X4-X3 {' '.join(f'{d:+.1f}' for d in d4)}")
    B58 = 1 << 58
    mxd = [v - rd[c[:5] + (c[5] & ~B58,)] for c, v in rd.items() if c[5] & B58 and c[:5] + (c[5] & ~B58,) in rd]
    if mxd: notes.append(f"MX-base {' '.join(f'{d:+.1f}' for d in mxd)} (best MX {min(v for c, v in rd.items() if c[5] & B58):.1f} vs non-MX {min(v for c, v in rd.items() if not c[5] & B58):.1f})")
    B20 = 1 << 20
    xpd = [v - rd[c[:5] + (c[5] & ~B20,)] for c, v in rd.items() if c[5] & B20 and c[:5] + (c[5] & ~B20,) in rd]
    if xpd: notes.append(f"XPF-base {' '.join(f'{d:+.1f}' for d in xpd)}")
    wqx_ = {c: v for c, v in t.items() if c[0] == 'wq' and len(c) > 9 and c[9]}
    wqd = [v - t[c[:9]] for c, v in wqx_.items() if c[:9] in t]
    if wqd: notes.append(f"wq xpf-base {' '.join(f'{d:+.1f}' for d in wqd)}")
    if layer == 'unpooler' and b <= 8:
        bys = {}
        for c, v in rd.items(): bys.setdefault(tuple(c[1:5]), []).append(v)
        notes.append('splits ' + ' '.join(f"{k}:{min(v):.1f}" for k, v in sorted(bys.items(), key=lambda kv: min(kv[1]))))
    if layer in ('pooler', 'o', 'qkv_gate') and b <= 32:
        bys = {}
        for c, v in rd.items():
            if c[5] & (B58 | B24): continue
            bys.setdefault(tuple(c[1:5]) + (1 << ((c[5] >> 11) & 3),), []).append(v)
        if len(bys) > 1: notes.append('structs ' + ' '.join(f"{k}:{min(v):.1f}" for k, v in sorted(bys.items(), key=lambda kv: min(kv[1]))))
    tl = [(c, v) for c, v in rd.items() if c[5] & B25 and not c[5] & B24]
    dt = [v - rd[c[:5] + (c[5] & ~B25,)] for c, v in tl if c[:5] + (c[5] & ~B25,) in rd]
    if dt: notes.append(f"TL2-base {' '.join(f'{d:+.1f}' for d in dt)}")
    pk = f"{pick[0]}{pick[1:5] if pick[0] == 'rd' else pick[1:4]}" + (f" {hex(pick[5])}" if pick[0] == 'rd' and len(pick) > 5 else '')
    tags = ''
    if pick[0] == 'rd' and len(pick) > 5:
        tags = ''.join(s for s, bit in (('BQ', B24), ('TL2', B25), ('X4', B26)) if pick[5] & bit and not (s == 'TL2' and pick[5] & B24))
    sec = re.search(r"2nd: ([0-9. ]+)", body)
    print(f"{layer:9s} m={b:<4d} judge {judge.get((layer, b), float('nan')):6.2f} | pick {pk} {tags} | best {min(t.values()):.1f}"
          + (f" | 2nd {sec.group(1).strip()}" if sec else '') + (' | ' + ' ; '.join(notes) if notes else ''))
