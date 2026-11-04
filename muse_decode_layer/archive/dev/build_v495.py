"""v495 = v494 + a T <= 8 PRD config from bf16_proj: RDXF(1, 1, 16, 1, 8, 741 | VE | LEAN [+ v << 60]) on a second packing
(WK 16, KU 8, ESR 32 plan), knob _PRD8 (env MUSE_PRD8, default 1: used when PRD is on and T <= 8).
usage: python3 dev/build_v495.py SRC(v494) OUT"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:110], n)
    s = s.replace(old, new)


rep("""RDXF(2, 2, 8, 1, 16, 3458764513828929649)
""", """RDXF(2, 2, 8, 1, 16, 3458764513828929649)
RDXF(1, 1, 16, 1, 8, 9007199263130341)
RDXF(1, 1, 16, 1, 8, 3467771713083671269)
""")
rep("""    st["uk_pr_esc"] = _uk_plan_rd_ve(S, KB, 8, 1, rows, cols, hb, lb, 1, 32).to(dev)
    st["uk_pr_base"], st["uk_pr_KB"] = comp["base"], KB
""", """    st["uk_pr_esc"] = _uk_plan_rd_ve(S, KB, 8, 1, rows, cols, hb, lb, 1, 32).to(dev)
    st["uk_pr_base"], st["uk_pr_KB"] = comp["base"], KB
    if _PRD8:   # v495: WK 16 / KU 8 packing for the MT 1 config at T <= 8 (bf16_proj)
        KU8 = KB // 16
        st["uk_pr8_units"] = comp["units"][:S].view(S, 1, 1, 16, KU8, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU8, S * 16, 1536).contiguous()
        st["uk_pr8_esc"] = _uk_plan_rd_ve(S, KB, 16, 1, rows, cols, hb, lb, 1, 32).to(dev)
""")
rep("""        _uk_mod32().rd_run(st["uk_pr_units"], h, pr, st["uk_pr_esc"], st["uk_pr_KB"], st["uk_pr_base"], 2, 2, 8, 1, 1, 8388721 + (_PRDV << 60))""",
    """        if _PRD8 and T <= 8 and "uk_pr8_units" in st:
            _uk_mod32().rd_run(st["uk_pr8_units"], h, pr, st["uk_pr8_esc"], st["uk_pr_KB"], st["uk_pr_base"], 1, 1, 16, 1, 1, 9007199263130341 + (_PRDV << 60))
        else:
            _uk_mod32().rd_run(st["uk_pr_units"], h, pr, st["uk_pr_esc"], st["uk_pr_KB"], st["uk_pr_base"], 2, 2, 8, 1, 1, 8388721 + (_PRDV << 60))""")
rep("""_PRDV = int(os.environ.get("MUSE_PRDV", "3"))""",
    """_PRDV = int(os.environ.get("MUSE_PRDV", "3"))
_PRD8 = int(os.environ.get("MUSE_PRD8", "1"))   # v495: T <= 8 PRD on RDXF(1, 1, 16, 1, 8, 741+VE+LEAN) (second packing)""")
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s.encode()))
