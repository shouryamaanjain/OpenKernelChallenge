#!/usr/bin/env python3
"""Line references into the research log, after lines were taken out of it.

The fact sheets in notes/summary/ cite the working log by line number (`log:120-124`, `L:88`, `LOG:7`, `Log:5`,
`rig/RESEARCH_LOG.md:300-310`, also with further ranges after a comma). The exported log has fewer lines than the
working log (the passages about the logistics of the judge runs were removed), so every cited number is mapped to the
line that holds the same text in the exported log.

    logref.py SOURCE_LOG EXPORTED_LOG FILE...      report what would change (no file is written)
"""
import difflib, re, sys

REF = re.compile(r"(?P<pre>(?<![A-Za-z0-9_/.-])(?:L|LOG|Log|log)|RESEARCH_LOG\.md):(?P<first>\d+(?:-\d+)?)"
                 r"(?P<more>(?:,\s?:?\d+(?:-\d+)?(?![\d.]*\s?(?:[A-Za-z%]|\d))(?!,\d{3}(?!\d)))*)")


def _tokens(line):
    return {t for t in re.findall(r"[A-Za-z0-9_]+(?:[.,][A-Za-z0-9_]+)*", line) if len(t) >= 2}


def _words(lines):
    """(word, line index) for every whitespace-separated word of a block of lines."""
    return [(w, i) for i, l in enumerate(lines) for w in l.split()]


def build_map(src_lines, dst_lines):
    """old 1-based line -> (first, last) 1-based lines of the exported log that hold its text, or None if removed.
    Unchanged lines map one to one. In a rewritten passage the words are aligned, so a line whose text was re-wrapped
    over two lines maps to both."""
    m = [None] * (len(src_lines) + 2)
    sm = difflib.SequenceMatcher(None, src_lines, dst_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                m[i1 + k + 1] = (j1 + k + 1, j1 + k + 1)
        elif tag == "replace":
            a, b = _words(src_lines[i1:i2]), _words(dst_lines[j1:j2])
            ws = difflib.SequenceMatcher(None, [w for w, _ in a], [w for w, _ in b], autojunk=False)
            hit = {}
            for t, x1, x2, y1, y2 in ws.get_opcodes():
                if t == "equal":
                    for k in range(x2 - x1):
                        i = a[x1 + k][1]; j = b[y1 + k][1]
                        lo, hi = hit.get(i, (j, j))
                        hit[i] = (min(lo, j), max(hi, j))
            for i in range(i2 - i1):
                if i in hit:
                    m[i1 + i + 1] = (j1 + hit[i][0] + 1, j1 + hit[i][1] + 1)
                elif i2 - i1 == j2 - j1:              # rewritten in place, line for line
                    m[i1 + i + 1] = (j1 + i + 1, j1 + i + 1)
    return m


def _one(rng, m, lost):
    a, _, b = rng.partition("-")
    a = int(a); b = int(b) if b else a
    if a >= len(m) or b >= len(m) or b < a:
        lost.append(rng); return rng
    kept = [m[i] for i in range(a, b + 1) if m[i] is not None]
    if not kept:
        lost.append(rng); return None
    lo, hi = min(x[0] for x in kept), max(x[1] for x in kept)
    return f"{lo}-{hi}" if hi > lo else str(lo)


def remap_text(text, m):
    """-> (new text, references changed, references whose whole range was removed)."""
    changed = 0; lost = []

    def sub(mo):
        nonlocal changed
        whole = mo.group(0); pre = mo.group("pre") + ":"
        body = whole[len(pre):]
        out = pre + re.sub(r"\d+(?:-\d+)?", lambda x: _one(x.group(0), m, lost) or x.group(0), body)
        if out != whole:
            changed += 1
        return out
    return REF.sub(sub, text), changed, lost


if __name__ == "__main__":
    src = open(sys.argv[1], encoding="utf-8").read().split("\n")
    dst = open(sys.argv[2], encoding="utf-8").read().split("\n")
    m = build_map(src, dst)
    print("source lines", len(src), "exported lines", len(dst), "removed", sum(1 for x in m[1:len(src) + 1] if x is None))
    for f in sys.argv[3:]:
        t = open(f, encoding="utf-8").read()
        new, changed, lost = remap_text(t, m)
        print(f"{f}: {len(REF.findall(t))} references, {changed} change, {len(lost)} point only at removed lines: {lost[:12]}")
