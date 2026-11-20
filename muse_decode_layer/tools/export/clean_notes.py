"""Strip operational chatter (quota / windows / leaderboard positions of other teams / coordination / withdrawals)
from a markdown research log, keeping every technical finding. Works on blocks: a header, or a bullet / paragraph
line plus its indented continuation lines. usage: python3 clean_notes.py IN OUT [--report REPORT]"""
import re, sys

src, out = sys.argv[1], sys.argv[2]
rep = sys.argv[sys.argv.index('--report') + 1] if '--report' in sys.argv else None
lines = open(src, encoding='utf-8', errors='replace').read().split('\n')

TEAMS = r'(OTHER_TEAM_HANDLES)'   # the list of other teams' handles was removed for publication
BLOCK_DROP = [
    r'\bquota\b', r'\bdaily (limit|cap|quota)', r'\bper_day\b', r'checks? left', r'scored (runs )?left', r'runs? left', r'submits? left',
    r'\bmidnight\b', r'\bat_reset\b', r'auto-?submit', r'rate limit', r'HTTP 429', r'\bresubmit',
    r'\bcoordinator\b', r'\bthe owner\b', r"owner's call", r'\bthe leader\b', r'\bleader is at\b', r'\bunused:', r'2\.345 rule', r'\bwithdrawal\b', r'do or die', r'\buser (asked|said|wants|decision|order)', r'USER DECISION',
    r'withdraw (older|the|our|all)', r'\bwithdrew\b', r'Board \d\d:\d\d UTC', r'board check', TEAMS,
    r'\bleaderboard\b', r'teams? >= ?\d', r'entries >= ?\d', r'public solutions copied', r'component boards?', r'layer #\d', r'\(#\d+\)', r'\bto_first\b.*\brank\b', r'top[- ]?(10|50)\b',
    r'(asked|told|messaged|pinged) the [a-z0-9_ -]*session', r'session (is|was) (idle|busy|holding|waiting)',
    r'holding (its|their) (scored )?runs', r'queue (is )?(free|light)', r'stand(s|ing)? by\b',
    r'H200 plan\b', r'submission window', r'window (closes|opens|over|plan)', r'\bplan(ned)? for (tonight|tomorrow|the window)',
    r'\b(tonight|today)\'s (checks|runs|submits)', r'use all (the )?(checks|submits|runs)',
]
FRAG = [
    (r'\s*[;,]?\s*\(?\s*board,? rank \d+[^);.]*\)?', ''), (r'\s*[;,]?\s*rank \d+(\s*\(overall[^)]*\))?', ''),
    (r'\s*[;,]?\s*to_first [\d.]+', ''), (r'\s*[;,]?\s*leader [A-Za-z0-9_-]+ [\d.]+', ''),
    (r'\s*[;,]?\s*[Bb]oard (entry )?(stays|is|=) [^.;)]*', ''), (r'\s*[;,]?\s*\(board\)', ''), (r',?\s*H200 window', ''),
    (r'\s*[;,]?\s*best so far,?', ''), (r'\s*\(user:[^)]*\)', ''), (r',\s*user:[^)]*', ''), (r'owner decision:\s*', 'decision: '), (r",?\s*coordinator's finding", ''),
]
blk_drop = [re.compile(p, re.I) for p in BLOCK_DROP]
frags = [(re.compile(p, re.I), r) for p, r in FRAG]

blocks, cur = [], []
for ln in lines:
    starts = ln.startswith('#') or re.match(r'^\s{0,1}([-*]|\d+\.)\s', ln) or (ln.strip() and not ln.startswith(' ') and not (cur and cur[-1].strip() and not cur[-1].startswith('#')))
    if ln.startswith('#') or re.match(r'^([-*]|\d+\.)\s', ln) or not ln.strip():
        if cur: blocks.append(cur)
        cur = [ln]
    else:
        cur.append(ln)
if cur: blocks.append(cur)

import textwrap
SPLIT = re.compile(r'(?<=[.;!?])\s+(?=[A-Za-z(*`\-0-9#])')

def apply_frags(t):
    for p, r in frags:
        t = p.sub(r, t)
    return t

kept, dropped = [], []
for b in blocks:
    text = '\n'.join(b)
    if b[0].startswith('#'):
        h = apply_frags(b[0])
        if any(p.search(h) for p in blk_drop):
            h = re.sub(r'\(([^)]*)\)', lambda m: '' if any(p.search(m.group(1)) for p in blk_drop) else m.group(0), h)
            h = re.sub(r'[,:]\s*(?=$)', '', h.rstrip())
        kept.append(h)
        if len(b) > 1:
            blocks.insert(blocks.index(b) + 1, b[1:])
        continue
    text = apply_frags(text)
    b = text.split('\n')
    if not any(p.search(text) for p in blk_drop):
        kept.append(text); continue
    m = re.match(r'^(\s*(?:[-*]|\d+\.)\s+)?', b[0])
    lead = m.group(1) or ''
    flat = ' '.join(x.strip() for x in b)[len(lead.strip()):].strip() if lead else ' '.join(x.strip() for x in b)
    sents = SPLIT.split(flat)
    keep_s = [x for x in sents if not any(p.search(x) for p in blk_drop)]
    dropped.extend(x for x in sents if any(p.search(x) for p in blk_drop))
    body = apply_frags(' '.join(keep_s)).strip()
    if len(re.sub(r'[^A-Za-z0-9]', '', body)) < 40:
        continue
    ind = ' ' * len(lead) if lead else ''
    kept.append(textwrap.fill(body, width=124, initial_indent=lead, subsequent_indent=ind if lead else '  ',
                              break_long_words=False, break_on_hyphens=False))
open(out, 'w').write('\n'.join(kept).rstrip() + '\n')
if rep:
    open(rep, 'w').write('\n\n'.join(dropped))
print(src, '->', out, 'blocks kept', len(kept), 'dropped', len(dropped), 'lines', len(lines), '->', sum(k.count('\n') + 1 for k in kept))
