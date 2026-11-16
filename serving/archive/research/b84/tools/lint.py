"""ASCII-only and line-length (<= 400) check of files."""
import sys

ok = True
for path in sys.argv[1:]:
    data = open(path, "rb").read()
    bad = [i for i, ch in enumerate(data) if ch > 127]
    if bad:
        ok = False
        print(f"NON-ASCII: {path} at byte {bad[0]}")
    limit = 88 if path.endswith(".py") else 120  # black / the JIT .clang-format ColumnLimit
    for n, line in enumerate(data.split(b"\n"), 1):
        if len(line) > 400:
            ok = False
            print(f"LONG LINE: {path}:{n} ({len(line)})")
        elif len(line) > limit:
            print(f"note: {path}:{n} is {len(line)} > {limit} columns")
        if line != line.rstrip():
            ok = False
            print(f"TRAILING WHITESPACE: {path}:{n}")
print("lint ok" if ok else "lint FAILED")
sys.exit(0 if ok else 1)
