#!/usr/bin/env python3
"""b114 task S: delete comment-only lines that patch-PL9q12.diff ADDS (comment text only; no code token changes).

    strip_comments.py stats TREE                     list deletable comment blocks per file (bytes, lines)
    strip_comments.py apply TREE MIN_LINES MIN_BYTES FILE [FILE ...]
                                                     delete, in the listed files, every deletable block of at least
                                                     MIN_LINES lines or MIN_BYTES bytes; writes TREE in place and
                                                     research/b114/strip-log.json (what was deleted)

A line is deletable when ALL hold:
  - it is a line the patch adds (+ lines of patch-PL9q12.diff hunks, new-file numbering);
  - Python: the line holds only a COMMENT token (tokenize), at bracket depth 0 (a comment inside brackets can
    keep ruff from joining the bracket: deleting it could reflow code);
  - C / CUDA: the line holds only comment text (literal-aware lexer); a /* */ comment spanning several lines is
    deleted whole or not at all, and only if no code shares its first or last line; no line of a macro
    continuation (previous line ends with a backslash), no // comment ending in a backslash;
  - it is not a marker (noqa, type:, fmt:, isort, pragma, pylint, ruff, NOLINT, clang-format, IWYU, SPDX, license)
    and its text does not occur in a tool that may grep for it (rig/**/*.py|sh, research/b11*/**).
Blocks = runs of consecutive deletable lines; blocks before a file's first line of code (its header) stay. After deleting a block, if it sat between two blank lines and the
blank run grew past both neighbours, added blank lines are dropped so the run keeps the larger neighbour's length.
"""
import glob
import io
import json
import os
import re
import sys
import tokenize

S = "/home/ubuntu/okc-work/serving"
PATCH = os.environ.get("STRIP_PATCH", f"{S}/patch-PL9q12.diff")
MARKER = re.compile(r"noqa|type:|fmt:|isort|pragma|pylint|ruff:|mypy|nosec|NOLINT|clang-format|IWYU|SPDX|[Ll]icen[cs]e|Copyright|-\*-")


def added_lines(patch):
    files, cur, lines = {}, None, open(patch).read().split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            cur = line.split(" b/", 1)[1]
            files[cur] = set()
        elif line.startswith("@@ ") and cur is not None:
            m = re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            old_left = int(m.group(1)) if m.group(1) is not None else 1
            new_no = int(m.group(2))
            new_left = int(m.group(3)) if m.group(3) is not None else 1
            while old_left > 0 or new_left > 0:
                i += 1
                h = lines[i]
                if h.startswith("\\"):
                    continue
                tag = h[:1]
                if tag == " ":
                    old_left -= 1; new_left -= 1; new_no += 1
                elif tag == "-":
                    old_left -= 1
                elif tag == "+":
                    files[cur].add(new_no); new_left -= 1; new_no += 1
                else:
                    raise SystemExit(f"bad hunk line in {cur}: {h!r}")
        i += 1
    return files


def corpus():
    paths = glob.glob(f"{S}/rig/**/*.py", recursive=True) + glob.glob(f"{S}/rig/**/*.sh", recursive=True)
    paths += glob.glob(f"{S}/research/b11*/**/*.py", recursive=True) + glob.glob(f"{S}/research/b11*/**/*.sh", recursive=True)
    text = []
    for p in paths:
        if "/rig/upstream/" in p or "/rig/exp-tree/" in p or "/tree-" in p or "/models/" in p:
            continue
        try:
            text.append(open(p, errors="replace").read())
        except OSError:
            pass
    return "\n".join(text)


def py_comment_lines(text):
    """Line numbers holding only a comment at bracket depth 0."""
    out, depth = set(), 0
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.OP and tok.string in "([{":
            depth += 1
        elif tok.type == tokenize.OP and tok.string in ")]}":
            depth -= 1
        elif tok.type == tokenize.COMMENT and depth == 0 and tok.line.strip().startswith("#"):
            out.add(tok.start[0])
    return out, []


def c_comment_lines(text):
    """(comment-only line numbers, multi-line /* */ spans as (first, last) that are deletable as a whole)."""
    n, i, line = len(text), 0, 1
    code, comment, spans, bad = {}, {}, [], set()
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1; i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            comment[line] = True
            if text[i:j].rstrip().endswith("\\"):
                bad.add(line)
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2) + 2
            first = line
            seg = text[i:j]
            for k in range(seg.count("\n") + 1):
                comment[first + k] = True
            last = first + seg.count("\n")
            if last > first:
                spans.append((first, last))
            line = last
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            code[line] = True
            line += text[i : j + 1].count("\n")
            i = j + 1
        else:
            if not c.isspace():
                code[line] = True
            i += 1
    raw = text.split("\n")
    only = {ln for ln in comment if not code.get(ln) and ln not in bad}
    # macro continuations: a line after one ending in a backslash
    only = {ln for ln in only if not (ln >= 2 and raw[ln - 2].rstrip().endswith("\\"))}
    ok_spans = []
    for a, b in spans:
        if all(k in only for k in range(a, b + 1)):
            ok_spans.append((a, b))
        else:
            only -= set(range(a, b + 1))
    return only, ok_spans


def deletable(tree, path, added, text_corpus):
    text = open(f"{tree}/{path}").read()
    raw = text.split("\n")
    if path.endswith(".py"):
        cand, spans = py_comment_lines(text)
    elif path.endswith((".cuh", ".cu", ".h", ".cpp", ".cc")):
        cand, spans = c_comment_lines(text)
    else:
        return text, set(), []
    keep_reason = {}
    out = set()
    for ln in sorted(cand):
        s = raw[ln - 1].strip()
        body = re.sub(r"^(#|//+|/\*+|\*+/?)\s*", "", s).rstrip("*/ ").strip()
        if ln not in added:
            continue
        if MARKER.search(s):
            keep_reason[ln] = "marker"; continue
        if len(body) >= 12 and body in text_corpus:
            keep_reason[ln] = "grepped"; continue
        out.add(ln)
    # spans: all or nothing
    for a, b in spans:
        if not all(k in out for k in range(a, b + 1)):
            out -= set(range(a, b + 1))
    return text, out, keep_reason


def blocks_of(lines_set):
    blocks, cur = [], []
    for ln in sorted(lines_set):
        if cur and ln == cur[-1] + 1:
            cur.append(ln)
        else:
            if cur:
                blocks.append(cur)
            cur = [ln]
    if cur:
        blocks.append(cur)
    return blocks


def main():
    cmd, tree = sys.argv[1], sys.argv[2].rstrip("/")
    added = added_lines(PATCH)
    text_corpus = corpus()
    if cmd == "stats":
        tot = 0
        for f in sorted(added):
            text, dl, kept = deletable(tree, f, added[f], text_corpus)
            raw = text.split("\n")
            bl = blocks_of(dl)
            b = sum(len(raw[ln - 1]) + 2 for ln in dl)
            tot += b
            big = [(len(x), sum(len(raw[ln - 1]) + 2 for ln in x)) for x in bl]
            ge2 = sum(bb for nl, bb in big if nl >= 2)
            print(f"{b:7d} B in {len(dl):4d} lines, {len(bl):3d} blocks (blocks of >= 2 lines: {ge2:6d} B); kept: "
                  f"{sum(1 for v in kept.values() if v == 'marker')} markers, {sum(1 for v in kept.values() if v == 'grepped')} grepped  {f}")
        print(f"total deletable diff bytes {tot}")
        return
    min_lines, min_bytes, files = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
    log = {}
    for f in files:
        text, dl, kept = deletable(tree, f, added[f], text_corpus)
        raw = text.split("\n")
        chosen = set()
        # The file's leading comments (before its first line of code) stay: what the file is.
        head = 0
        for idx, x in enumerate(raw, 1):
            t = x.strip()
            if t and not t.startswith(("#pragma once", "#include", "//", "/*", "*", "#!", "# ")) and t != "#":
                break
            head = idx
        for blk in blocks_of(dl):
            if blk[-1] <= head:
                continue
            size = sum(len(raw[ln - 1]) + 2 for ln in blk)
            if len(blk) >= min_lines or size >= min_bytes:
                chosen.update(blk)
        # blank-line runs: a removed block between blanks must not leave a longer blank run than its neighbours
        drop = set(chosen)
        for blk in blocks_of(chosen):
            a, b = blk[0], blk[-1]
            before = 0
            k = a - 1
            while k >= 1 and k not in drop and raw[k - 1].strip() == "":
                before += 1; k -= 1
            after_lines = []
            k = b + 1
            while k <= len(raw) and k not in drop and raw[k - 1].strip() == "":
                after_lines.append(k); k += 1
            if before and after_lines:
                excess = before + len(after_lines) - max(before, len(after_lines))
                for k in after_lines[:excess]:
                    if k in added[f]:
                        drop.add(k)
        new = [x for idx, x in enumerate(raw, 1) if idx not in drop]
        open(f"{tree}/{f}", "w").write("\n".join(new))
        log[f] = {"comment_lines": sorted(chosen), "blank_lines": sorted(drop - chosen),
                  "bytes": sum(len(raw[ln - 1]) + 1 for ln in drop)}
        print(f"{f}: deleted {len(chosen)} comment lines + {len(drop - chosen)} blank lines, {log[f]['bytes']} B of file text")
    json.dump(log, open(f"{S}/research/b114/strip-log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
