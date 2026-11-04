# derive a build: python3 scratch/runs34/mk_variant.py <src.py> <dst.py> <module> "<python dict of (layer, m) -> incumbent>" [margin] [note]
# checks every new incumbent is in CANDS (adds it if missing and the kernel is instantiated: caller's responsibility)
import ast, re, sys
src, dst, mod, ovr = sys.argv[1], sys.argv[2], sys.argv[3], ast.literal_eval(sys.argv[4])
margin = sys.argv[5] if len(sys.argv) > 5 else None
note = sys.argv[6] if len(sys.argv) > 6 else ''
s = open(src).read()
i0 = s.index("\nINCUMBENT = "); i1 = s.index("\n", i0 + 1)
inc = ast.literal_eval(s[i0 + len("\nINCUMBENT = "):i1])
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for k, c in ovr.items():
    assert c in cd[k], (k, c, 'not in CANDS')
    print(k, inc.get(k), '->', c); inc[k] = c
s = s[:i0] + "\nINCUMBENT = " + repr(inc) + s[i1:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{mod}"')
j0 = s.index("\nTUNE_MARGIN = "); j1 = s.index("\n", j0 + 1)
line = s[j0 + 1:j1]
if margin is not None:
    line = re.sub(r"^TUNE_MARGIN = [0-9.]+", f"TUNE_MARGIN = {margin}", line)
if note: line += f"; {note}"
s = s[:j0 + 1] + line + s[j1:]
open(dst, 'w').write(s)
print(dst, len(s.encode()), line[:100])
