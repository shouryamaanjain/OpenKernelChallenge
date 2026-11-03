# v435 UFL: front-loaded unit split for the plain (non-z) wgemm, prew bit 22 (4 units per CTA from CTA 0; CTAs enter in
# blockIdx order behind the predecessor's exits), used by the T <= 8 unpooler when _UFL (v1: after the sibling moe).
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("const int zk_ = ZM ? ((prew >> 24) & 0xff) : 0;   // v433 ZFL: front-loaded units per CTA",
    "const int zk_ = ZM ? ((prew >> 24) & 0xff) : (((prew >> 22) & 1) ? 4 : 0);   // v433 ZFL / v435 UFL: front-loaded units per CTA")
rep("""        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW | (_XFIRST_W << 23))""",
    """        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW | (_XFIRST_W << 23) | ((_UFL & 1) << 22))""")
rep('_UZK = int(os.environ.get("MUSE_UZK", "0"))   # v433 ZFL: z-mode unpooler units per CTA, front-loaded (0 = even split)\n',
    '_UZK = int(os.environ.get("MUSE_UZK", "0"))   # v433 ZFL: z-mode unpooler units per CTA, front-loaded (0 = even split)\n'
    '_UFL = int(os.environ.get("MUSE_UFL", "0"))   # v435: T <= 8 plain unpooler front-loaded (4 units per CTA)\n')
rep("if ((prew >> 16) & 0x7f) __nanosleep(((prew >> 16) & 0x7f) * 1000);", "if ((prew >> 16) & 0x3f) __nanosleep(((prew >> 16) & 0x3f) * 1000);   // v435: bit 22 = UFL")
open(out, "w").write(s)
print(out, len(s.encode()))
