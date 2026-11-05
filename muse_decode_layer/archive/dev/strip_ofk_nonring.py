"""Free room in a final whose OFK runs only as the ring variant at T 9-32 (_OFK 12 = _OFK_RING 12, final60g lineage):
drop the non-ring ofk kernel + launcher (the `ofk` host op becomes a TORCH_CHECK stub, never called at those defaults) and
the dead T <= 8 ring instance (ofkr<8, 2, 14>; T <= 16 maps to the 16-row instance with a matching 16-row x map).
usage: python3 dev/strip_ofk_nonring.py IN OUT"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
n0 = len(s.encode())


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


import re
ok = re.search(r'_OFK = int\(os.environ.get\("MUSE_OFK", "(\d+)"\)\)', s).group(1)
okr = re.search(r'_OFK_RING = int\(os.environ.get\("MUSE_OFK_RING", "(\d+)"\)\)', s).group(1)
assert int(ok) & ~int(okr) == 0 and int(ok) & 3 == 0, ("non-ring OFK or T <= 8 OFK live", ok, okr)
a = s.index("constexpr int OFK_KC = 16;\ntemplate <int TN, int NWG> constexpr int ofk_smem()")
b = s.index("void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap) {", a)
e = s.index("\nelse ofk_launch<32, 2>(xm3, wp, o, T, N, zp, zn4, (int)pcap);\n}\n", b) + len("\nelse ofk_launch<32, 2>(xm3, wp, o, T, N, zp, zn4, (int)pcap);\n}\n")
s = s[:a] + "void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap) { TORCH_CHECK(false, \"ofk: non-ring variant stripped\"); }\n" + s[e:]
assert "OFK_KC" not in s and "ofk_launch" not in s and "ofk_kernel" not in s, "leftover non-ring ofk references"
rep("""const int TN = T <= 8 ? 8 : T <= 16 ? 16 : 32;
CUtensorMap xm3;
make_map_x3(&xm3, x.data_ptr(), T, K, TN, 16);""", """const int TN = T <= 16 ? 16 : 32;
CUtensorMap xm3;
make_map_x3(&xm3, x.data_ptr(), T, K, TN, 16);""")
rep("""if (TN == 8) ofkr_launch<8, 2, 14>(xm3, wp, o, T, N, zp, zn4, pc);
else if (TN == 16) {""", """if (TN == 16) {""")
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()), "bytes (%+d)" % (len(s.encode()) - n0))
