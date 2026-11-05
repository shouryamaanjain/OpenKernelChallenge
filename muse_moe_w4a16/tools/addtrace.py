"""Add startup trace points (slots 60-69) to a submission copy: python tools/addtrace.py in.py out.py"""
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(a, b, must=True):
    global s
    if a not in s:
        if must: raise SystemExit('pattern not found: ' + a[:80])
        return
    s = s.replace(a, b)
s = s.replace("item < 100) TRACE(10 + item);", "item < 40) TRACE(10 + item);")
s = re.sub(r"st < 24 && !S\.wtr\) TRACE\(7([01]) \+ 2 \* st\)", r"st < 0 && !S.wtr) TRACE(7\1 + 2 * st)", s)
rep("  if (S.nW[1] > 0) cta_range(S, 1, lane);", "  if (lane == 0) TRACE(60);\n  if (S.nW[1] > 0) cta_range(S, 1, lane);\n  if (lane == 0) TRACE(62);", must=False)
rep("""  for (int ph = 0; ph < 2; ph++)
    if (S.nW[ph] > 0) cta_range(S, ph, lane);""", """  if (lane == 0) TRACE(60);
  for (int ph = 0; ph < 2; ph++) {
    if (S.nW[ph] > 0) cta_range(S, ph, lane);
    if (lane == 0) TRACE(61 + ph);
  }""", must=False)
rep("""    build_pairs(S, p, warp, lane);
""", """    build_pairs(S, p, warp, lane);
    if (warp == 0 && lane == 0) TRACE(63);
""")
rep("""      prepack_x(p, S, warp, lane);
""", """      prepack_x(p, S, warp, lane);
      if (warp == 0 && lane == 0) TRACE(64);
""", must=False)
rep("""    prepack_x(p, S, lane);
    __syncwarp();""", """    prepack_x(p, S, lane);
    __syncwarp();
    if (lane == 0) TRACE(64);""", must=False)
rep("""    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    consumer(p, S""", """    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (warp == 0 && lane == 0) TRACE(65);
    consumer(p, S""")
import re as _re
_m = _re.search(r"  if \(tid == 0\) \{ S\.rr = p\.rr; S\.wtr = 0;[^\n]*\}\n  __syncthreads\(\);", s)
assert _m, 'init pattern'
s = s[:_m.end()] + "\n  if (tid == 0) TRACE(66);" + s[_m.end():]
_m = _re.search(r"  if \(warp == 0\) \{\n    build_order\(S, lane[^)]*\);\n    __syncwarp\(\);", s)
assert _m, 'build_order pattern'
_blk = _m.group(0).replace("  if (warp == 0) {\n", "  if (warp == 0) {\n    if (lane == 0) TRACE(68);\n") + "\n    if (lane == 0) TRACE(69);"
s = s[:_m.start()] + _blk + s[_m.end():]
rep("""    if (lane == 0) {
      S.first = 0;""", """    if (lane == 0) TRACE(61);
    if (lane == 0) {
      S.first = 0;""", must=False)

# --- W13 -> W2 handoff: first W2 B load (start / counter ready / rows loaded), helper's ready flags of order[0..2]
_a = "    const __nv_bfloat16* src = p.inter + (size_t)pair * HD + kbase;\n"
if _a in s:
    s = s.replace(_a, _a + "    const bool trc = warp == 0 && lane == 0 && !S.wtr2;\n    if (trc) TRACE(50);\n", 1)
    for _w in ["    while (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) __nanosleep(64);\n",
               "      __syncwarp();\n    }\n    int ns = 64;\n"]:
        if _w in s:
            s = s.replace(_w, _w.replace("    int ns = 64;\n", "") + "    if (trc) TRACE(51);\n" + ("    int ns = 64;\n" if "int ns = 64" in _w else ""), 1)
            break
    _e = """      __nanosleep(ns);
      ns = min(ns * 2, 512);
#endif
    }
  }
}"""
    if _e in s:
        s = s.replace(_e, """      __nanosleep(ns);
      ns = min(ns * 2, 512);
#endif
    }
    if (trc) { TRACE(52); S.wtr2 = 1; }
  }
}""", 1)
    s = s.replace("  int rr;                    // Params::rr", "  int rr;                    // Params::rr\n  int wtr2;", 1)
    s = _re.sub(r"(if \(tid == 0\) \{ S\.rr = p\.rr; S\.wtr = 0;)", r"\1 S.wtr2 = 0;", s, count=1)
_h = """      *reinterpret_cast<volatile int*>(&S.ready1[lane]) = 1;
      done1 = true;
"""
if _h in s:
    s = s.replace(_h, _h + """      if (S.order[0] == lane) TRACE(56);
      if (S.order[1] == lane) TRACE(57);
      if (S.order[2] == lane) TRACE(58);
""", 1)

s = re.sub(r'load_inline\("muse_moe_(\w+)"', r'load_inline("muse_moe_\1_st"', s)
open(dst, 'w').write(s)
print('wrote', dst)
