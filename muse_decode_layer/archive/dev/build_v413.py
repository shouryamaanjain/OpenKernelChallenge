"""v413 moe8 consumer dry-pass mode (H200 stamps sub_m8il22: the 16 consumer warps' pre-wait dry pass runs until 3.6 us,
overlapping the FR routing warp's post-wait routing 1.3 -> 4.1 us; the first weight TMA waits for the routing): grid
bits 54-55 (knob _M8CDRY): 0 = every consumer warp runs the dry iteration (as before), 1 = none, 2 = one warp per SM
sub-partition per half (warps 0-3 W2, 8-11 W13). The dry iteration touches no barrier, so skipping it is protocol-safe.
usage: python3 dev/build_v413.py src.py out.py"""
import sys

src_f, out_f = sys.argv[1:3]
full = open(src_f).read()
a = full.index('\nMOE8_SRC = r"""') + 1
b = full.index('"""', a + 20)
src = full[a:b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:100])
    src = src.replace(old, new)


rep("int froute;\n", "int froute;\nint cdry;\n")
rep("""for (int k = -1;; k++) {
const bool dry = k < 0;
if (k <= 0) {""", """for (int k = -1;; k++) {
if (k < 0 && (p.cdry == 1 || (p.cdry == 2 && (warp & 4)))) continue;   // v413: lighter consumer dry pass
const bool dry = k < 0;
if (k <= 0) {""")
rep("""p.froute = (int)((grid >> 51) & 0x1) && x.size(0) == 1;
""", """p.froute = (int)((grid >> 51) & 0x1) && x.size(0) == 1;
p.cdry = (int)((grid >> 54) & 0x3);
""")
full = full[:a] + src + full[b:]


def rep2(old, new, cnt=1):
    global full
    n = full.count(old)
    assert n == cnt, (n, old[:100])
    full = full.replace(old, new)


rep2("""((1 << 51) if fr else 0)""", """((1 << 51) if fr else 0) | (_M8CDRY << 54)""")
rep2("""_M8WARM = int(os.environ.get("MUSE_M8WARM", "1"))
""", """_M8WARM = int(os.environ.get("MUSE_M8WARM", "1"))
_M8CDRY = int(os.environ.get("MUSE_M8CDRY", "0"))   # v413: consumer dry pass 0 all / 1 none / 2 one warp per SMSP
""")
open(out_f, "w").write(full)
compile(full, out_f, "exec")
print("wrote", out_f, len(full.encode()))
