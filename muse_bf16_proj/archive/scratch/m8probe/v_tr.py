def patch(src):
    def r(o, n):
        assert src.count(o) == 1, (src.count(o), o[:80])
        return src.replace(o, n)
    src = r("""if (!dry) {
__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb) * 8);
M8T(3 + 2 * k);
}
{
const int un = dry ? DRYU : getu(k + 1);
if (dry || (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF))) load_bq(un, dry);
}""", """if (!dry) {
if (threadIdx.x == 0 && k == 0) TF(60);
__syncwarp();
if (threadIdx.x == 0 && k == 0) TF(61);
if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb) * 8);
if (threadIdx.x == 0 && k == 0) TF(62);
M8T(3 + 2 * k);
}
{
const int un = dry ? DRYU : getu(k + 1);
if (dry || (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF))) load_bq(un, dry);
if (!dry && threadIdx.x == 0 && k == 0) TF(63);
}""")
    return src
