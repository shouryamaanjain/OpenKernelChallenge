# Tonight's family verdicts from H200 [tune] lines: for every candidate family, in how many buckets one of its twins
# was the pick, or within NEAR us of the pick in round 2 (or round 1 when no round-2 pair exists). Families (by the
# exp30 encoding): rd code bits 59 UN4, 60 UNF, 61 ACC2, 62 EF, 44-45 TPL (exp26+ numbering; in exp21 / exp22 logs TPL is
# bits 61-62 - pass --tpl61 for those), m=16 32-warp occupancy shapes ((2,1,8,1), (2,1,16,1), (2,1,8,2)), new rd shapes
# ((1,1,8,4), (1,1,4,8), (1,1,8,8)), dg stagger (code >= 10000), mq stagger (ABL & 12288), og stagger (7-field og).
#   python3 scratch/runs32/families.py [--tpl61] log.txt [...]
import ast, re, sys, collections, os
NEAR = float(os.environ.get('NEAR', '0.10'))
args = sys.argv[1:]
tpl61 = '--tpl61' in args
logs = [a for a in args if not a.startswith('--')]
OCC = {(2, 1, 8, 1), (2, 1, 16, 1), (2, 1, 8, 2)}
NEWRD = {(1, 1, 8, 4), (1, 1, 4, 8), (1, 1, 8, 8)}
def fams(c):
    out = []
    if c[0] == 'rd':
        code = c[5]
        if (code >> 59) & 1: out.append('UN4')
        if (code >> 60) & 1: out.append('UNF')
        if tpl61:
            if (code >> 61) & 3: out.append('TPL')
        else:
            if (code >> 61) & 1: out.append('ACC2')
            if (code >> 62) & 1: out.append('EF')
            if (code >> 44) & 3: out.append('TPL')
        if tuple(c[1:5]) in OCC: out.append('OCC')
        if tuple(c[1:5]) in NEWRD: out.append('NEWRD')
        if (code >> 11) & 3: out.append('WR')
    if c[0] == 'dg' and c[4] >= 10000: out.append('DGSTAG')
    if c[0] == 'mq' and c[7] & (4096 | 8192): out.append('MQSTAG')
    if c[0] == 'og' and len(c) > 6: out.append('OGSTAG')
    if c[0] == 'wqx' and c[4] & (128 | 512): out.append('WQXSTAG')
    if c[0] == 'wq' and len(c) > 13 and c[13]: out.append('WQSTAG')
    return out
stat = collections.defaultdict(lambda: {'picked': [], 'near': [], 'seen': set()})
for log in logs:
    for line in open(log, errors='ignore'):
        g = re.match(r"\[tune\] (\w+) m=(\d+): (.*) -> (\(.*\))\s*$", line.strip())
        if not g: continue
        layer, b, body, pick = g.group(1), int(g.group(2)), g.group(3), ast.literal_eval(g.group(4))
        first = body.split(' | 2nd:')[0]
        t1 = []
        for cs, v in re.findall(r"(\('[a-z0-9]+', [^|]*?\)) ([0-9.]+)(?: \||$)", first):
            try: t1.append((ast.literal_eval(cs), float(v)))
            except Exception: pass
        sec = re.search(r"2nd: ([0-9. ]+)", body)
        t2 = {}
        if sec:
            top = sorted(range(len(t1)), key=lambda i: t1[i][1])[:5]
            for j, v in zip(top, sec.group(1).split()): t2[t1[j][0]] = float(v)
        tp = t2.get(pick) if pick in t2 else dict(t1).get(pick)
        key = (os.path.basename(log), layer, b)
        for c, v in t1:
            for f in fams(c):
                stat[f]['seen'].add(key)
                if c == pick: stat[f]['picked'].append((key, c))
                else:
                    tv = t2.get(c, v if not t2 else None)
                    if tv is not None and tp is not None and tv - tp <= NEAR: stat[f]['near'].append((key, c, round(tv - tp, 2)))
        for f in fams(pick):
            stat[f]['seen'].add(key)
            if (key, pick) not in stat[f]['picked']: stat[f]['picked'].append((key, pick))
for f in sorted(stat):
    s = stat[f]
    print(f"{f:7s}: buckets seen {len(s['seen']):3d} | picked {len(s['picked']):2d} | within {NEAR} us {len(s['near']):2d} -> "
          + ('KEEP' if s['picked'] or s['near'] else 'drop'))
    for k, c in s['picked'][:6]: print(f"    picked {k[0]} {k[1]} m={k[2]}: {c}")
    for k, c, d in s['near'][:4]: print(f"    near   {k[0]} {k[1]} m={k[2]}: {c} +{d}")
