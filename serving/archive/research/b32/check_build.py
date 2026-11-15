"""Batch 32: full / rows8 / rows32 of wt-b + combine_per_warp.diff against wt-b's SASS; the timeline build's
resources. Run in okc-serve with the GPU hidden: python3 -I check_build.py"""
import re
import subprocess

OBJ = "/usr/local/cuda/bin/cuobjdump"
C = "/work/serving/research/b32/compile"
WTB = {"route_rows": "/work/serving/research/b29/compile/base/route_rows.o",
       "full": "/work/serving/research/b29/compile/base/full.o",
       "rows8": "/work/serving/research/b30/compile/base/rows8.o",
       "rows32": "/work/serving/research/b30/compile/base/rows32.o"}


def norm(path):
    out = []
    for l in subprocess.run([OBJ, "-sass", path], capture_output=True, text=True).stdout.splitlines():
        if re.match(r"\s+/\*[0-9a-f]{4,6}\*/", l):
            out.append(re.sub(r"\s+/\*.*\*/", "", re.sub(r"/\*[0-9a-f]{4,6}\*/", "", l, count=1)).rstrip())
    return out


def res(path):
    r = subprocess.run([OBJ, "-res-usage", path], capture_output=True, text=True).stdout
    m = re.search(r"moe_kernel.*?\n\s*(REG:\d+ STACK:\d+ SHARED:\d+ LOCAL:\d+)", r, re.S)
    return m.group(1) if m else "?"


ok = True
for b, ref in WTB.items():
    if b == "route_rows": continue
    same = norm(ref) == norm(f"{C}/c1/{b}.o")
    ok &= same
    print(f"{b} without the flag: SASS {'identical to' if same else 'DIFFERS from'} wt-b's; {res(f'{C}/c1/{b}.o')}")
a, t = norm(WTB["route_rows"]), norm(f"{C}/c1tl/route_rows.o")
log = open(f"{C}/c1tl/route_rows.log").read()
spill = sorted(set(re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)))
warn = [l for l in log.splitlines() if re.search(r"warning|C75\d\d", l)]
print(f"route_rows with -DTEST_TIMELINE: {res(f'{C}/c1tl/route_rows.o')}; spills {spill}; ptxas warnings {len(warn)}; "
      f"{len(a)} -> {len(t)} instructions; globaltimer reads {sum('GLOBALTIMER' in l for l in t)}, clock reads "
      f"{sum('SR_CLOCK' in l for l in t)}")
print("RESULT:", "default builds identical" if ok else "DEFAULT BUILD SASS CHANGED")
