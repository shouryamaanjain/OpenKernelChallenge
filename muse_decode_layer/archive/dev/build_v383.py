"""v383 = v375 + moe8 XB (grid bit 50, knob _M8XB, default 1): at T = 1 the producer thread bulk-copies the token's
x row (8 KB) into shared memory right before its first weight TMA (same thread: x lands first in the SM's FIFO) and
no longer waits for the consumer warps' B-load barrier (BLDB); the consumers take their B fragments from shared memory
after the x barrier. Removes the consumers' pre-wait dry pass (M8WARM) + x global loads from the first-TMA critical path
(H100 stamps: tables -> first TMA 1.0 us median, H200 2.05 us).
usage: python dev/build_v383.py SRC OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


# --- shared-memory layout: one more barrier (XLB) and an 8 KB x row after the table
rep("constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 2;",
    "constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 3;")
rep("constexpr int TABB = IFR + NXB, BLDB = TABB + 1;", "constexpr int TABB = IFR + NXB, BLDB = TABB + 1, XLB = BLDB + 1;")
rep("constexpr int SMEM_BYTES = TAB_OFF + (int)sizeof(Tab);",
    "constexpr int XB_OFF = (TAB_OFF + (int)sizeof(Tab) + 127) / 128 * 128;\nconstexpr int SMEM_BYTES = XB_OFF + HD * 2;")
# --- params
rep("int prew2;\n", "int prew2;\nint xbulk;\n")
rep("p.prew2 = (int)((grid >> 44) & 0x1);\n", "p.prew2 = (int)((grid >> 44) & 0x1);\np.xbulk = (int)((grid >> 50) & 0x1) && x.size(0) == 1;\n")
# --- barrier init
rep("mbar_init(bars_s + TABB * 8, 1); mbar_init(bars_s + BLDB * 8, NCW);",
    "mbar_init(bars_s + TABB * 8, 1); mbar_init(bars_s + BLDB * 8, NCW); mbar_init(bars_s + XLB * 8, 1);")
# --- producer: x row first, then weights without the BLDB wait
old_p = """if (k == 0) {
n = 0;
mbar_wait(bars_s + TABB * 8, 0);
if (p.rflag && p.ecap > 0) bwait = true;
else mbar_wait(bars_s + BLDB * 8, 0);"""
new_p = """if (k == 0) {
n = 0;
mbar_wait(bars_s + TABB * 8, 0);
if (p.xbulk) {
mbar_expect_tx(bars_s + XLB * 8, HD * 2);
tma_load_ef(smem_u32(smem + XB_OFF), p.x, HD * 2, bars_s + XLB * 8, pol_keep);
} else if (p.rflag && p.ecap > 0) bwait = true;
else mbar_wait(bars_s + BLDB * 8, 0);"""
rep(old_p, new_p)
# --- consumers: B fragments from shared memory when xbulk
old_lb = """auto load_bq = [&](int ui, bool dry) {
const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
const bool valid = !dry && idx < S.ntok[e];
const __nv_bfloat16* src = p.x + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;"""
new_lb = """auto load_bq = [&](int ui, bool dry) {
const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
const bool valid = !dry && idx < S.ntok[e];
if (p.xbulk && !dry) {
const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(smem + XB_OFF) + warp * KPW + 16 * c;
#pragma unroll
for (int jj = 0; jj < JPW; jj++)
#pragma unroll
for (int hh = 0; hh < 2; hh++)
bq[jj][hh] = valid ? *reinterpret_cast<const uint4*>(xs + jj * 64 + 8 * hh) : make_uint4(0u, 0u, 0u, 0u);
return;
}
const __nv_bfloat16* src = p.x + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;"""
rep(old_lb, new_lb)
old_c = """if (k == 0) {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
mbar_wait(bars_s + TABB * 8, 0);
n = 0;
}"""
new_c = """if (k == 0) {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
mbar_wait(bars_s + TABB * 8, 0);
if (p.xbulk) mbar_wait(bars_s + XLB * 8, 0);
n = 0;
}"""
rep(old_c, new_c)
# --- layer knob (grid bit 50)
rep("_M8LTRIG = int(os.environ.get(\"MUSE_M8LTRIG\", \"1\"))\n",
    "_M8LTRIG = int(os.environ.get(\"MUSE_M8LTRIG\", \"1\"))\n_M8XB = int(os.environ.get(\"MUSE_M8XB\", \"1\"))   # v383: T = 1 x row by the producer's bulk copy\n")
# the T = 1 production call (non-fused, non-hybrid): add bit 50
old_call = "m8.moe8_run(pn, ids, data[\"local_start\"], st[\"mw1\"], st[\"mw2q\"], st[\"mgs1\"], st[\"mgs2\"], st[\"m8z\"], st[\"mgrid\"] | (_M8CAP << 16) | (_M8DYN << 32) | (_M8FRONT << 49) | (_M8WARM << 40) | (_M8ETMA << 41) | (_M8LTRIG << 42"
assert s.count(old_call) == 2, s.count(old_call)
i1 = s.index(old_call)
i2 = s.index(old_call, i1 + 1)   # the second one is the production (moeprep then moe8) path
s = s[:i2] + old_call + " | (_M8XB << 50)" + s[i2 + len(old_call):]
s = s.replace('"muse_layer_v287_m8"', '"muse_layer_v383_m8"')
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
