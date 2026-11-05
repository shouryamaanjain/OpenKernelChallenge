def patch(src):
    p0 = src.index("if (pw) {\nconstexpr int DRYU = 0;")
    p1 = src.index('return;\n}\n#endif\nasm volatile("griddepcontrol.wait;" ::: "memory");\nM8T(1);', p0)
    pre, pw, post = src[:p0], src[p0:p1], src[p1:]
    c0 = pw.index("const int g = lane >> 2, c = lane & 3;\nint n = 0;\nuint4 bq[JPW][2];")
    a, cons = pw[:c0], pw[c0:]
    def r(t, o, n):
        assert t.count(o) == 1, (t.count(o), o[:80])
        return t.replace(o, n)
    cons = r(cons, "const int g = lane >> 2, c = lane & 3;\nint n = 0;\nuint4 bq[JPW][2];",
             "const int g = lane >> 2, c = lane & 3;\nint n = 0;\nuint4 bq[JPW][2];\n"
             "int uc0 = UL_PEND, uc1 = UL_PEND, uc2 = UL_PEND, uc3 = UL_PEND;\n"
             "auto cgetu = [&](int kq) -> int { const int v = kq == 0 ? uc0 : kq == 1 ? uc1 : kq == 2 ? uc2 : kq == 3 ? uc3 : UL_PEND; return v == UL_PEND ? getu(kq) : v; };")
    cons = r(cons, """if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
mbar_wait(bars_s + TABB * 8, 0);""", """if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
mbar_wait(bars_s + TABB * 8, 0);
uc0 = *reinterpret_cast<volatile int*>(&S.ul[0]); uc1 = *reinterpret_cast<volatile int*>(&S.ul[1]);
uc2 = *reinterpret_cast<volatile int*>(&S.ul[2]); uc3 = *reinterpret_cast<volatile int*>(&S.ul[3]);""")
    cons = r(cons, "const int uf = dry ? DRYU : getu(0);", "const int uf = dry ? DRYU : cgetu(0);")
    cons = r(cons, "const int ui = dry ? DRYU : getu(k);", "const int ui = dry ? DRYU : cgetu(k);")
    cons = r(cons, "const int un = dry ? DRYU : getu(k + 1);", "const int un = dry ? DRYU : cgetu(k + 1);")
    cons = r(cons, "const int nt = ztargets(dry ? DRYU : getu(kk), zt);", "const int nt = ztargets(dry ? DRYU : cgetu(kk), zt);")
    return pre + a + cons + post
