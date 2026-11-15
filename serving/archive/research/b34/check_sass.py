"""Batch 34: SASS of the four expert builds of each kernel diff against wt-b's (normalized: addresses and encodings
stripped). Run in okc-serve with the GPU hidden: python3 -I check_sass.py d01 d02"""
import re
import subprocess
import sys

OBJ = "/usr/local/cuda/bin/cuobjdump"
BASE = {"route_rows": "/work/serving/research/b29/compile/base/route_rows.o",
        "full": "/work/serving/research/b29/compile/base/full.o",
        "rows8": "/work/serving/research/b30/compile/base/rows8.o",
        "rows32": "/work/serving/research/b30/compile/base/rows32.o"}


def norm(path):
    out = []
    for l in subprocess.run([OBJ, "-sass", path], capture_output=True, text=True).stdout.splitlines():
        if re.match(r"\s+/\*[0-9a-f]{4,6}\*/", l):
            out.append(re.sub(r"\s+/\*.*\*/", "", re.sub(r"/\*[0-9a-f]{4,6}\*/", "", l, count=1)).rstrip())
    return out


ok = True
for v in sys.argv[1:]:
    for b, ref in BASE.items():
        a, c = norm(ref), norm(f"/work/serving/research/b34/compile/{v}/{b}.o")
        same = a == c
        ok &= same
        print(f"{v} {b}: {len(c)} instructions, SASS {'identical to' if same else 'DIFFERS from'} wt-b ({len(a)})")
print("RESULT:", "identical" if ok else "DIFFERS")
