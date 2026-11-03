"""write a candidate: an RTCOST hybrid with per-bucket tuned tables.
usage: python scratch/mkrtcand.py in_rtcost.py out.py 'bucket:A1,..,A8/B1,..,B8' ..."""
import sys
s = open(sys.argv[1]).read()
assert "\n_X_RTCOSTS = {}\n" in s and "-DOKC_RTCOST=1" in s
d = {}
for spec in sys.argv[3:]:
    b, tabs = spec.split(":")
    ta, tb = tabs.split("/")
    d[int(b)] = (tuple(int(v) for v in ta.split(",")), tuple(int(v) for v in tb.split(",")))
    assert len(d[int(b)][0]) == 8 and len(d[int(b)][1]) == 8
s = s.replace("\n_X_RTCOSTS = {}\n", "\n_X_RTCOSTS = " + repr(d) + "  # tuned on the H200 (tlab1 / tlab2)\n")
open(sys.argv[2], "w").write(s)
print("wrote", sys.argv[2], d)
