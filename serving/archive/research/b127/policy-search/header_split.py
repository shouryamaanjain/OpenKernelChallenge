"""where does the lookup's assistant-span gain come from? Span start variants: (S0) the team's definition, anchor = the
token before <start> (reproduces 5,903 / 1,347); (S2) serving-faithful: <start> assistant are prompt tokens, anchor =
`assistant`, tokens = header + <msg> + content + end; (S3) content only: anchor = <msg>. Steps charged where they
start; header = rows before the first content token."""
import numpy as np, common as C
import seqeval as E
P, F = E.P, E.F
AG = [r for r in P if r['group'] == 'agentic']
RULES = {'walk': lambda t: np.zeros(len(t['m']), bool), 'armed': lambda t: (t['m'] >= 12) & (np.prod(t['_pw'][:, :3], 1) < 0.7),
         'union': lambda t: t['u_union'], '(ii)': lambda t: t['u_cons'], 'hind': lambda t: (t['m'] >= 3) & (t['a'] < 7) & (t['d'] > 0)}
for r in P + F:
    r['_tab']['_pw'] = r['pw']


def spans(r, mode):
    seq, pos = r['seq'], r['pos']; lo, hi = int(pos[0]), int(pos[-1]); out = []
    for ts in np.nonzero((seq[:-1] == C.START) & (seq[1:] == C.ASSIST))[0]:
        u = int(ts) + 2
        while u < len(seq) and seq[u] not in (C.MSG, C.EOT, C.EOM, C.START):
            u += 1
        if u >= len(seq) or seq[u] != C.MSG:
            continue
        e = u + 1
        while e < len(seq) and seq[e] not in (C.EOT, C.EOM):
            e += 1
        if e >= len(seq):
            continue
        s0 = int(ts)
        if not (s0 - 1 >= lo and s0 - 1 + min(e - s0 + 1, 220) - 1 <= hi and r['valid'][s0 - 1 - lo: s0 - 1 - lo + min(e - s0 + 1, 220)].all()):
            continue  # keep exactly the team's 76 spans
        s = {'S0': int(ts), 'S2': int(ts) + 2, 'S3': u + 1}[mode]
        n = min(e - s + 1, 220 - (s - int(ts)))  # same end point as S0's cap
        out.append((s - 1 - lo, n, u + 1 - s))  # k0, n tokens, header tokens
    return out


for mode in ('S0', 'S2', 'S3'):
    row = []
    for nm, fn in RULES.items():
        S = Sh = Th = T = 0
        for r in AG:
            t = r['_tab']; acc = np.where(fn(t), t['chain'], t['walk'])
            for k0, n, h in spans(r, mode):
                st, vis = C.seq_span(acc, k0, n)
                S += st; T += n; Sh += sum(1 for v in vis if v - k0 < h); Th += max(h, 0)
        row.append((nm, S, T, Sh, Th))
    w = row[0][1]
    print(f'{mode}: tokens {row[0][2]} (header {row[0][4]}) | ' + ' | '.join(f'{nm} {S} ({100*(w/S-1):+.2f}% v walk; header steps {Sh})' for nm, S, T, Sh, Th in row))
# fresh replies: header = output tokens up to and including the first <msg>
for lab, clip in (('fresh clipped', True), ('fresh 220', False)):
    row = []
    for nm, fn in RULES.items():
        S = Sh = Tt = Th = 0
        for r in F:
            t = r['_tab']; acc = np.where(fn(t), t['chain'], t['walk'])
            out = r['seq'][r['prompt_len']:]
            h = int(np.nonzero(out == C.MSG)[0][0]) + 1
            n = C.clip_len(r) if clip else r['n_out']
            st, _, vis = (C.seq_fresh(acc, n))
            S += st; Tt += n; Th += h; Sh += sum(1 for v in vis if v < h)
        row.append((nm, S, Tt, Sh, Th))
    w = row[0][1]
    print(f'{lab}: tokens {row[0][2]} (header {row[0][4]}) | ' + ' | '.join(f'{nm} {S} ({100*(w/S-1):+.2f}%; hdr steps {Sh})' for nm, S, T, Sh, Th in row))
