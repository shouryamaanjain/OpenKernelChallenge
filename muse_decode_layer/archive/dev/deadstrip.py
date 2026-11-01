"""Release step: drop top-level '#ifdef X ... #endif' blocks (no #else / #elif inside at their level) from every embedded
CUDA source (NAME_SRC = r\"\"\"...\"\"\" or r'''...''') when X is never defined anywhere in the file (no '#define X', no '-DX').
Same compiled code, fewer bytes. usage: python dev/deadstrip.py in.py out.py"""
import re, sys
s = open(sys.argv[1]).read()
defined = set(re.findall(r'#define\s+([A-Za-z_]\w*)', s)) | set(re.findall(r'-D([A-Za-z_]\w*)', s))
out, pos, removed = [], 0, 0
blocks = [(m.end(), s.index('"""', m.end())) for m in re.finditer(r'^[A-Z0-9_]+_SRC = r"""', s, re.M)]
blocks += [(m.end(), s.index("'''", m.end())) for m in re.finditer(r"^[A-Z0-9_]+_SRC = r'''", s, re.M)]
for a, b in sorted(blocks):
    lines = s[a:b].split("\n")
    keep = [True] * len(lines)
    stack = []   # (start line, dead candidate, had_else)
    for i, l in enumerate(lines):
        t = l.strip()
        if re.match(r'#\s*if', t):
            m = re.match(r'#\s*ifdef\s+(\w+)\s*$', t)
            stack.append([i, bool(m) and m.group(1) not in defined, False])
        elif re.match(r'#\s*(else|elif)', t) and stack:
            stack[-1][2] = True
        elif re.match(r'#\s*endif', t) and stack:
            st, dead, had_else = stack.pop()
            if dead and not had_else and not any(x[1] and not x[2] for x in stack):
                for j in range(st, i + 1):
                    keep[j] = False
    body = "\n".join(l for l, k in zip(lines, keep) if k)
    removed += (b - a) - len(body)
    out.append(s[pos:a]); out.append(body); pos = b
out.append(s[pos:])
r = "".join(out)
compile(r, sys.argv[2], "exec")
open(sys.argv[2], "w").write(r)
print(f"wrote {sys.argv[2]} {len(r.encode())} bytes (removed {removed})")
