import re, sys, os, hashlib
p = sys.argv[1]
data = open(p, 'rb').read()
print("bytes", len(data), "sha256", hashlib.sha256(data).hexdigest()[:16])
text = data.decode('utf-8')
files = []
cur = None
added_long = []
bad = []
nonascii = 0
for ln, line in enumerate(text.split('\n'), 1):
    if line.startswith('diff --git '):
        m = re.match(r'diff --git a/(\S+) b/(\S+)', line)
        a, b = m.group(1), m.group(2)
        files.append((a, b))
        if a != b: bad.append(("rename-like header", ln, line))
        cur = b
    elif line.startswith(('rename from', 'rename to', 'copy from', 'copy to', 'similarity index')):
        bad.append(("rename/copy", ln, line))
    elif line.startswith('Binary files') or line.startswith('GIT binary patch'):
        bad.append(("binary", ln, line))
    elif line.startswith(('old mode', 'new mode', 'deleted file mode')):
        bad.append(("mode/delete", ln, line))
    elif line.startswith('new file mode'):
        if not line.endswith('100644'): bad.append(("new file mode", ln, line))
    elif line.startswith('+') and not line.startswith('+++'):
        if len(line) - 1 > 400:
            added_long.append((ln, len(line) - 1, cur))
        if any(ord(c) > 127 for c in line): nonascii += 1
print("files", len(files))
outside = [b for a, b in files if not b.startswith('python/sglang/')]
loader = [b for a, b in files if b.startswith('python/sglang/srt/model_loader/')]
exts = {}
for a, b in files:
    e = os.path.splitext(b)[1]; exts[e] = exts.get(e, 0) + 1
print("outside python/sglang:", outside)
print("under model_loader:", loader)
print("extensions:", exts)
print("added lines > 400 chars:", added_long[:5], len(added_long))
print("max added line length:", max((len(l)-1 for l in text.split('\n') if l.startswith('+') and not l.startswith('+++')), default=0))
print("added lines with non-ascii chars:", nonascii)
print("bad headers:", bad[:10], len(bad))
print("size ok (<=400000):", len(data) <= 400000)
