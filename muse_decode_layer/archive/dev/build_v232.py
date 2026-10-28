"""v232 = v231 + moeprep without its pre-wait dry routing pass at T > 32 (clear bit 2 = 4): there moeprep follows the
cuBLAS pooler GEMM, which never releases dependents early, so the dry pass (code warming meant to run under the PDL
wait) ran on the critical path: routing CTAs exited 3.5-3.7 us after the RMS CTAs (local per-CTA stamps, v16 / v32).
Knob _MPDRY32 (1 = keep the dry pass at T > 32, v231 behaviour). Also _QCARVE default -1 (driver's choice).
usage: python build_v232.py sub_v231.py sub_v232.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)


rep("    for (int pass = 0; pass < 2; pass++) {\n        if (pass == 0 && (clear & 2)) PDL_TRIGGER();",
    "    for (int pass = (clear & 4) ? 1 : 0; pass < 2; pass++) {   // clear bit 2: no dry pass (moeprep launches after its producer)\n        if (pass == 0 && (clear & 2)) PDL_TRIGGER();")
rep("ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st[\"router_bias\"], st[\"g_preexp\"], pn, ids, wts, T, 1, h, 0)",
    "ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st[\"router_bias\"], st[\"g_preexp\"], pn, ids, wts, T, 1, h, 0 if _MPDRY32 else 4)")
rep("_QCARVE = 100 ", "_MPDRY32 = 0   # T > 32: moeprep's pre-wait dry routing pass (1: on, v231)\n_QCARVE = -1 ")
s = re.sub(r'"muse_layer_v231', '"muse_layer_v232', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
