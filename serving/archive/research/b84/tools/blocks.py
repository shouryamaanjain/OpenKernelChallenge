"""List comment blocks (runs of consecutive comment-only lines, or /* */ blocks) in a C++ file, largest first."""
import re, sys
path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
lines = open(path).read().split("\n")
blocks = []
i = 0
total_comment = 0
while i < len(lines):
    s = lines[i].strip()
    if s.startswith("//"):
        j = i
        while j < len(lines) and lines[j].strip().startswith("//"):
            j += 1
        size = sum(len(l) + 1 for l in lines[i:j])
        blocks.append((size, i + 1, j - i, lines[i].strip()[:110]))
        i = j
    elif s.startswith("/*"):
        j = i
        while j < len(lines) and "*/" not in lines[j]:
            j += 1
        j += 1
        size = sum(len(l) + 1 for l in lines[i:j])
        blocks.append((size, i + 1, j - i, lines[i].strip()[:110]))
        i = j
    else:
        i += 1
tot = sum(b[0] for b in blocks)
# trailing comments
trail = 0
for l in lines:
    s = l.strip()
    if not s.startswith("//") and "//" in l and not s.startswith("#include"):
        trail += len(l) - l.index("//")
print(f"{path}: {len(open(path).read())} B, comment-line blocks {tot} B in {len(blocks)} blocks, trailing ~{trail} B; multi-line blocks: {sum(b[0] for b in blocks if b[2]>1)} B")
for b in sorted(blocks, reverse=True)[:n]:
    print(f"  {b[0]:6d} B  L{b[1]:5d} x{b[2]:3d}  {b[3]}")
