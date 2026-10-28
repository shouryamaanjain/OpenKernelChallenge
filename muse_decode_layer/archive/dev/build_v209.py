"""v209 = v207 + moe8 W2 code warming (knob _M8WARM, grid bit 40): the consumer warps run one dry W2 pass (k = -1:
unit 0's targets, ring slot contents as they are, no barrier waits / arrives, no red.adds) right after the cluster wait,
while the first weight stage is still in flight (~3 us idle). The first real W2 then runs with its instructions cached
(local H100: the first W2 half took 5751 cycles vs 1831 warm = ~2 us of cold instruction fetch behind the TMA bytes).
usage: python build_v209.py src.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:80], n)
    s = s.replace(old, new)


# Params: warm flag
rep("  int dynpct;\n  int* pool;\n};", "  int dynpct;\n  int* pool;\n  int warm;   // grid bit 40: dry W2 pass before the first stage (instruction warming)\n};")
rep("  p.dynpct = (int)((grid >> 32) & 0xFF);   // grid bits 32..39: dynamic tail, percent of the units (0: off)\n",
    "  p.dynpct = (int)((grid >> 32) & 0xFF);   // grid bits 32..39: dynamic tail, percent of the units (0: off)\n"
    "  p.warm = (int)((grid >> 40) & 0x1);     // grid bit 40: dry W2 pass (instruction warming)\n")

# consumer loop: k from -1 when warming (dry W2 pass on unit 0's targets)
old_loop = "    for (int k = 0;; k++) {\n      const int ui = getu(k);\n      const bool has = ui != UL_END;\n      float* zt[MAXT / 2];"
new_loop = ("    const int kst = (p.warm && getu(0) != UL_END) ? -1 : 0;   // -1: a dry W2 pass first (instruction warming)\n"
            "    for (int k = kst;; k++) {\n      const int ui = k >= 0 ? getu(k) : UL_END;\n      const bool has = ui != UL_END;\n      float* zt[MAXT / 2];")
rep(old_loop, new_loop)
rep("      if (k >= 1) {   // ---- W2 of unit k - 1: rows [2048 rank, +2048) of its quad slice x all 64 features\n        const int kk = k - 1;\n",
    "      if (k >= 1 || k < 0) {   // ---- W2 of unit k - 1: rows [2048 rank, +2048) of its quad slice x all 64 features\n"
    "        const bool dry = k < 0;   // warming pass: unit 0's targets, no waits / arrives / reductions, n restored\n"
    "        const int kk = dry ? 0 : k - 1;\n        const int n_save = n;\n")
rep("        mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);\n",
    "        if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);\n")
# the W2 half loop's full wait (the W13 one is "mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);" too: pick the W2 one by context)
old_w2wait = ("          M8F(kk + 1, 15 + 3 * h);\n          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);\n")
rep(old_w2wait, "          M8F(kk + 1, 15 + 3 * h);\n          if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);\n")
rep("            if (hb == NBAT - 1 && lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);   // after the dependent stores\n            const int rb",
    "            if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);   // after the dependent stores\n            const int rb")
rep("                red_add_v4(zt[i] + rb, v);\n", "                if (!dry) red_add_v4(zt[i] + rb, v);\n")
rep("        if (lane == 0) mbar_arrive(bars_s + (IFR + j) * 8);   // done with buffer j (b0 / b1 went into the MMAs above)\n      }\n",
    "        if (lane == 0 && !dry) mbar_arrive(bars_s + (IFR + j) * 8);   // done with buffer j (b0 / b1 went into the MMAs above)\n"
    "        if (dry) n = n_save;\n      }\n")
rep("      M8F(k, 21);\n      if (!has) break;\n", "      M8F(k, 21);\n      if (!has && k >= 0) break;\n")

# layer knob + grid bit 40 on every moe8_run call
rep("_M8DYN = 0   # moe8: percent of the quad groups claimed dynamically (0: off)\n",
    "_M8DYN = 0   # moe8: percent of the quad groups claimed dynamically (0: off)\n"
    "_M8WARM = int(os.environ.get(\"MUSE_M8WARM\", \"1\"))   # moe8: dry W2 pass before the first stage (instruction warming)\n")
n0 = s.count("(_M8DYN << 32)")
assert n0 >= 3, n0
s = s.replace("(_M8DYN << 32)", "(_M8DYN << 32) | (_M8WARM << 40)")
s = re.sub(r'"muse_layer_v207(_attn|_moe|_m8|_uk)?"', lambda m: f'"muse_layer_v209{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "moe8_run sites", n0)
