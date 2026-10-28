"""v217 = v216 with moeh half units (64-row K-split units for small-N groups, MH_HALF) and the full width set
(MH_NV); release moeh defaults MSMAX 32 + LDSM + STG; variants 1 HALF 16, 2 HALF 32, 3 HALF 32 + NV 1.
Was: v216 = v215 + fork B's moe8 start-up path (dev/build_v250 -> v251 -> v252: pre-warm, moeprep early release, late
trigger) + moeh in release form (dev/moeh/release.py: dev-only blocks and comments dropped) with defaults mma.sync up to
N 32 + ldmatrix B fragments (ab54's best, Bm32ld 0.9710) and variants _MOEHV: 1 MH_GPS8=8 (n8 units take 8 granules per
stage), 2 MH_WSIG (per-warp epilogue counters, no CTA barrier), 3 MH_STG (staged 16-byte epilogue stores).
usage: python build_v216.py out.py [tag]"""
import os, re, subprocess, sys, importlib.util
D = "/home/ubuntu/okc-work/muse_decode_layer/"
OUT = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else "v217"
tmp = os.path.dirname(os.path.abspath(OUT))
subprocess.run([sys.executable, D + "dev/build_v215.py", D + "sub_v211.py", OUT + ".a.py", "v215"], check=True, stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, D + "dev/build_v250.py", OUT + ".a.py", OUT + ".b.py"], check=True, stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, D + "dev/build_v251.py", OUT + ".b.py", OUT + ".c.py"], check=True, stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, D + "dev/build_v252.py", OUT + ".c.py", OUT + ".d.py"], check=True, stdout=subprocess.DEVNULL)
s = open(OUT + ".d.py").read()
for x in "abcd":
    os.remove(OUT + "." + x + ".py")
sys.path.insert(0, D + "dev/moeh")
import release, moeh_src
rel = "#define MH_MSMAX 32\n#define MH_LDSM\n#define MH_STG\n" + release.drop_small_wgmma(release.release_src(moeh_src.MOEH_SRC))
i = s.index("MOEH_SRC = r'''") + len("MOEH_SRC = r'''")
j = s.index("'''", i)
s = s[:i] + rel + s[j:]
old = '_MOEH_VARIANTS = [[], ["-DMH_LDSM"], ["-DMH_GPS=2"], ["-DMH_MSMAX=32", "-DMH_LDSM"]]'
assert s.count(old) == 1, s.count(old)
s = s.replace(old, '_MOEH_VARIANTS = [[], ["-DMH_HALF=16"], ["-DMH_HALF=32"], ["-DMH_HALF=32", "-DMH_NV=1"]]')
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8|_mh)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
