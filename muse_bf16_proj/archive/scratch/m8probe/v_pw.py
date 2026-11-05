def patch(src):
    def r(o, n):
        assert src.count(o) == 1, (src.count(o), o[:80])
        return src.replace(o, n)
    src = r("if (!dry) mbar_wait(bars_s + (PKB + b) * 8, (k / NPK) & 1);",
            "if (!dry) mbar_wait(bars_s + (PKB + b) * 8, (k / NPK) & 1);\nif (!dry && k == 0 && lane == 0 && _tfs) _tfw[48] = clock64();")
    src = r("const float gsc = S.gs1[e] * rr;", "if (!dry && k == 0 && lane == 0 && _tfs) _tfw[49] = clock64();\nconst float gsc = S.gs1[e] * rr;")
    src = r("""if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
if (threadIdx.x == 0 && n < 12) TF(3 * n + 2);""", """if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
if (threadIdx.x == 0 && n < 12) TF(3 * n + 2);
if (lane == 0 && k == 0 && i == 3 && _tfs) _tfw[warp * 3] = clock64();""")
    src = r("""if (!dry && threadIdx.x == 0 && n < 12) TF(3 * n + 1);
if (k == 0 && i == 0) M8T(48);""", """if (!dry && threadIdx.x == 0 && n < 12) TF(3 * n + 1);
if (!dry && lane == 0 && k == 1 && i == 0 && _tfs) _tfw[warp * 3 + 2] = clock64();
if (k == 0 && i == 0) M8T(48);""")
    a = """if (!dry && threadIdx.x == 0 && n < 12) TF(3 * n);
if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
if (!dry && threadIdx.x == 0 && n < 12) TF(3 * n + 1);
if (!dry && lane == 0 && k == 1"""
    src = r(a, a.replace("if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);",
                         "if (!dry && lane == 0 && k == 1 && i == 0 && _tfs) _tfw[warp * 3 + 1] = clock64();\nif (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);"))
    return src
