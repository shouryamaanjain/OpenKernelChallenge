exec(open('/work/muse_bf16_proj/scratch/m8probe/v_pw.py').read())
_base_patch = patch
def patch(src):
    src = _base_patch(src)
    o = """{
const int un = dry ? DRYU : getu(k + 1);
if (dry || (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF))) load_bq(un, dry);
}"""
    n = """#ifndef M8_FIXED
{
const int un = dry ? DRYU : getu(k + 1);
if (dry || (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF))) load_bq(un, dry);
}
#else
if (dry) load_bq(DRYU, true);
#endif"""
    p0 = src.index("if (pw) {\nconstexpr int DRYU = 0;")
    assert src.count(o, p0) >= 1
    i = src.index(o, p0)
    return src[:i] + n + src[i + len(o):]
