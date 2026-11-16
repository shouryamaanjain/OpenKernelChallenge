"""Apply a comment-diet spec to an original file.

    python3 apply_spec.py SPEC ORIG OUT [--report TSV]

SPEC: blocks of
    @@ A-B        replace original lines A..B (1-based, inclusive) with the lines that follow
    @@! A-B       same, but the range may hold code lines (mixed or docstring lines; the code checkers vouch)
An empty body deletes the range. Trailing blank lines of a body are dropped. Lines starting with '#@' are spec comments.
Without '!', every original line in the range must be a comment-only line ('//' or '#' after indentation) or blank.
"""
import re
import sys

spec_path, orig_path, out_path = sys.argv[1:4]
report = sys.argv[sys.argv.index("--report") + 1] if "--report" in sys.argv else None
orig = open(orig_path).read().split("\n")
is_py = orig_path.endswith(".py")
cmt = "#" if is_py else "//"

entries = []
cur = None
for raw in open(spec_path).read().split("\n"):
    if raw.startswith("#@"):
        continue
    m = re.match(r"^@@(!?) (\d+)(?:-(\d+))?\s*$", raw)
    if m:
        cur = {"mixed": m.group(1) == "!", "a": int(m.group(2)), "b": int(m.group(3) or m.group(2)), "body": []}
        entries.append(cur)
        continue
    if cur is None:
        if raw.strip():
            sys.exit(f"text before the first header: {raw!r}")
        continue
    cur["body"].append(raw)

errors = []
for e in entries:
    while e["body"] and not e["body"][-1].strip():
        e["body"].pop()
    a, b = e["a"], e["b"]
    if not (1 <= a <= b <= len(orig)):
        errors.append(f"bad range {a}-{b}")
        continue
    if not e["mixed"]:
        for k in range(a - 1, b):
            s = orig[k].strip()
            if s and not s.startswith(cmt):
                errors.append(f"L{k + 1} is not a comment line: {orig[k]!r}")
    for line in e["body"]:
        if not e["mixed"] and line.strip() and not line.strip().startswith(cmt):
            errors.append(f"replacement for {a}-{b} has a non-comment line: {line!r}")
    for k in range(a - 1, b):
        for tag in ("clang-format", "NOLINT", "noqa", "type: ignore", "fmt:"):
            if tag in orig[k] and not any(tag in l for l in e["body"]):
                errors.append(f"L{k + 1} holds a tooling directive ({tag}) the replacement drops")
    # warn when a plain range cuts a comment block, or the replacement's indentation differs
    if not e["mixed"] and e["body"]:
        ind = lambda s: len(s) - len(s.lstrip())
        if any(ind(l) != ind(orig[a - 1]) for l in e["body"] if l.strip()):
            print(f"note: {a}-{b} replacement indentation differs from the original's ({ind(orig[a - 1])})")
    if not e["mixed"]:
        if a >= 2 and orig[a - 2].strip().startswith(cmt) and orig[a - 2].strip():
            print(f"note: {a}-{b} starts inside a comment block (L{a - 1} is a comment)")
        if b < len(orig) and orig[b].strip().startswith(cmt):
            print(f"note: {a}-{b} ends inside a comment block (L{b + 1} is a comment)")
entries.sort(key=lambda e: e["a"])
for x, y in zip(entries, entries[1:]):
    if y["a"] <= x["b"]:
        errors.append(f"overlap {x['a']}-{x['b']} / {y['a']}-{y['b']}")
if errors:
    print("\n".join(errors))
    sys.exit(1)

out = list(orig)
rows = []
for e in sorted(entries, key=lambda e: -e["a"]):
    a, b = e["a"], e["b"]
    old = orig[a - 1 : b]
    out[a - 1 : b] = e["body"]
    old_b = sum(len(l) + 1 for l in old)
    new_b = sum(len(l) + 1 for l in e["body"])
    rows.append((a, b, old_b, new_b, old[0].strip()[:150]))
open(out_path, "w").write("\n".join(out))
saved = sum(r[2] - r[3] for r in rows)
print(f"{orig_path.split('/')[-1]}: {len(entries)} edits, {saved} B of text saved, {sum(len(r) for r in [])}")
if report:
    with open(report, "w") as f:
        for r in sorted(rows):
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]}\n")
