# Build <dst> = <src> with compact [tune] lines: the 12 fastest first-round candidates (sorted) + the 2nd round, so the
# judge's 16000-char log tail keeps every bucket (v130's tail lost its first two buckets).
#   python3 scratch/runs31/mk_tuneprint.py <src.py> <dst.py> <module>
import re, sys
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
old = '''        print(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + fin + f" -> {best}", flush=True)'''
new = '''        top12 = sorted(range(len(ok)), key=lambda i: ts[i])[:12]   # compact: the judge keeps a 16000-char log tail
        print(f"[tune] {layer} m={b}: " + " | ".join(f"{ok[i]} {ts[i] * 1e3:.1f}" for i in top12) + (f" | +{len(ok) - 12} more" if len(ok) > 12 else "") + fin + f" -> {best}", flush=True)'''
assert src.count(old) == 1
src = src.replace(old, new)
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes')
