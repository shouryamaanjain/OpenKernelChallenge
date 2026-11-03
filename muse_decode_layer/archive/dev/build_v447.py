"""v447 OGX: the wgemm host dispatch passes the o-proj grid for TN 16 / 24 / 32 (v434's _OGRID16 only switched the stage
count: the grid argument was dropped and every T > 8 o-proj ran 132 CTAs), and a 10-stage choice for those grid-set
launches (host switch g_ogs via ogs_set, knob _OGS 8 / 10). Default unchanged (_OGT 8 -> no grid at T > 8).
usage: python dev/build_v447.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


args = "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew"
for tn in (16, 24, 32):
    cond = f"else if (TN == {tn} && grid) " if tn != 32 else "else if (grid) "
    rep(f"{cond}wgemm_launch<{tn}, 8>{args});",
        f"{cond}{{ if (g_ogs == 10) wgemm_launch<{tn}, 10>{args}, grid); else wgemm_launch<{tn}, 8>{args}, grid); }}   // v447 OGX")
rep("static int g_cdr = 0;\n", "static int g_cdr = 0;\nstatic int g_ogs = 8;   // v447: o-proj stages for grid-set launches at T > 8\nvoid ogs_set(int64_t v) { g_ogs = (int)v; }\n")
rep('CPP_SRC = """\nvoid cdr_set(int64_t v);\n', 'CPP_SRC = """\nvoid cdr_set(int64_t v);\nvoid ogs_set(int64_t v);\n')
rep('functions=["cdr_set", ', 'functions=["cdr_set", "ogs_set", ')
rep('    ext.cdr_set(_CDR if data["config"]["tokens"] >= _CDR_MINT else 0)\n',
    '    ext.cdr_set(_CDR if data["config"]["tokens"] >= _CDR_MINT else 0)\n    ext.ogs_set(_OGS)\n')
rep('_CDR = int(os.environ.get("MUSE_CDR", "', '_OGS = int(os.environ.get("MUSE_OGS", "8"))   # v447: o-proj stages (8 / 10) when a grid is set at T > 8\n_CDR = int(os.environ.get("MUSE_CDR", "')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
