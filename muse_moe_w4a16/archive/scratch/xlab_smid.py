"""add an SM-id vs phase-A-end print to an mkxlab file's dbg section (needs tools/patch_smid.py in its source)"""
import sys
s = open(sys.argv[1]).read()
old = """            print(f"xlab dbg2 {tag} bs={bs:3d} s{seed}: " + " | ".join(parts2), flush=True)"""
new = old + """
            try:
                smv = dbg[G * 8:G * 8 + G * 32].view(G, 32)[:, 11].cpu().tolist()
                aend = ((tt[:, 2] - t00) / 1000.0).tolist()
                fast = set(list(range(32, 44)) + list(range(78, 88)) + [126, 127])
                order = sorted(range(G), key=lambda c: -aend[c])
                late = order[:16]
                early = order[-16:]
                fl = sum(1 for c in late if int(smv[c]) in fast); fe = sum(1 for c in early if int(smv[c]) in fast)
                fa = sum(1 for c in range(G) if int(smv[c]) in fast)
                print(f"xlab smid {tag} bs={bs:3d} s{seed}: fast-class CTAs all {fa}/{G}, among 16 latest A {fl}, 16 earliest A {fe}; "
                      f"latest: " + " ".join(f"c{c}/sm{int(smv[c])}:{aend[c]:.0f}" for c in late[:8]), flush=True)
            except Exception as ex:
                print("xlab smid failed", ex, flush=True)"""
assert s.count(old) == 1
s = s.replace(old, new)
open(sys.argv[2], "w").write(s)
print("patched ->", sys.argv[2])
