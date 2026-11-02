# Print HGMMA / WARPGROUP / barrier sequence of the main consumer loop of a kernel: wgseq.py MODULE FILTER LOOPSTART_HEX LOOPEND_HEX
import sys, re, subprocess
mod, flt, a0, a1 = sys.argv[1], sys.argv[2], int(sys.argv[3], 16), int(sys.argv[4], 16)
so = f"/root/.cache/torch_extensions/py312_cu130/{mod}/{mod}.so"
lines = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout.split("\n")
on = False
for l in lines:
    m = re.search(r"Function : (\S+)", l)
    if m: on = flt in m.group(1)
    if not on: continue
    m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", l)
    if m:
        a = int(m.group(1), 16)
        if a0 <= a <= a1 and re.search(r"HGMMA|QGMMA|GMMA|WARPGROUP|BAR|SYNCS|WARPSYNC|DEPBAR|LDSM|STSM|SHFL|BRA", m.group(2)):
            print(f"{a:6x} {m.group(2)[:110]}")
