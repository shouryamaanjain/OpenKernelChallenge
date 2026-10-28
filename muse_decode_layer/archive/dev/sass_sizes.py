"""SASS instruction count per kernel of compiled torch-extension modules (cuobjdump -sass on each .so).
usage: python sass_sizes.py /root/.cache/torch_extensions/py312_cu130/muse_layer_v219* [--detail NAME]"""
import subprocess, sys, re, glob, collections
paths = [p for a in sys.argv[1:] if not a.startswith("--") for p in glob.glob(a)]
detail = sys.argv[sys.argv.index("--detail") + 1] if "--detail" in sys.argv else None
for d in sorted(paths):
    so = glob.glob(d + "/*.so")
    if not so:
        continue
    out = subprocess.run(["cuobjdump", "-sass", so[0]], capture_output=True, text=True).stdout
    cur, cnt, ops = None, collections.Counter(), collections.defaultdict(collections.Counter)
    for line in out.split("\n"):
        m = re.match(r"\s+Function : (\S+)", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"\s+/\*[0-9a-f]{4,}\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", line)
        if m and cur:
            cnt[cur] += 1
            ops[cur][m.group(2).split(".")[0]] += 1
    print(f"== {d.split('/')[-1]}")
    for k, v in sorted(cnt.items(), key=lambda x: -x[1]):
        dm = subprocess.run(["c++filt", k], capture_output=True, text=True).stdout.strip()
        print(f"  {v:6d}  {dm[:150]}")
        if detail and detail in dm:
            print("     ", ", ".join(f"{o} {n}" for o, n in ops[k].most_common(40)))
