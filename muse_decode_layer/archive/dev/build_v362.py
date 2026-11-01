"""v362 = v361 + LEAN in the layer's rd copy (the muse_bf16_proj session's v120 patch, their code: the rd loop's next-unit
W / x loads from running pointers advanced one step stride per unit instead of 64-bit n * sstride index math; H200 qkv
m=1 -0.38, m=8 -0.26 us in their same-run tuner). rd code word widened to 64 bits (code bit 53 -> OPT bit 30); the T <= 8
qkv config (d1 / v1) gets the LEAN twin. Knob _QLEAN (1 = on).
usage: python3 dev/build_v362.py sub_v361.py sub_v362.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()
i = s.index('UK_SRC = r"""')
j = s.index('"""', i + 14)
uk = s[i:j]


def rp(t, old, new, cnt=1):
    n = t.count(old)
    assert n == cnt, (old[:100], n)
    return t.replace(old, new)


uk = rp(uk, "__host__ __device__ constexpr int code_xj(int c) {", "__host__ __device__ constexpr int code_xj(long long c) {")
uk = rp(uk, "__host__ __device__ constexpr int code_wr(int c)", "__host__ __device__ constexpr int code_wr(long long c)")
uk = rp(uk, "__host__ __device__ constexpr int code_cp(int c)", "__host__ __device__ constexpr int code_cp(long long c)")
uk = rp(uk, "__host__ __device__ constexpr int code_opt(int c)", "__host__ __device__ constexpr int code_opt(long long c)")
uk = rp(uk, "__host__ __device__ constexpr int code_ob(int c, int wk)", "__host__ __device__ constexpr int code_ob(long long c, int wk)")
uk = rp(uk, "(((c >> 30) & 1) << 16); }", "(((c >> 30) & 1) << 16) | (int)(((c >> 53) & 1) << 30); }   // v362: code bit 53 = LEAN")
uk = rp(uk, "constexpr bool EH = !F11 && (OPT & 65536);",
        "constexpr bool EH = !F11 && (OPT & 65536);\n"
        "  // v362 (muse_bf16_proj v120 LEAN, OPT 1073741824): the loop's next-unit loads from running pointers\n"
        "  constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !(OPT & 512);")
uk = rp(uk, "  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;\n",
        "  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;\n"
        "  // LEAN: the next unit the loop loads (W: CP > 0 ? CP : ST ahead, x: ST ahead), advanced one step stride per unit\n"
        "  const uint8_t* wrn = wl + (size_t)(CP > 0 ? CP : ST) * sstride;\n"
        "  const __nv_bfloat16* xrn = xl + (size_t)ST * 64;\n")
uk = rp(uk, "    if (!XJ) loadx(slot, n);\n  };\n",
        "    if (!XJ) loadx(slot, n);\n  };\n"
        "  auto issue_wn = [&](int n) {   // LEAN: the loop's next cp.async unit (n >= CP) from the running pointer\n"
        "#pragma unroll\n"
        "    for (int r = 0; r < RT; r++) {\n"
        "      const uint8_t* p = wrn + r * UB;\n"
        "      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * 1536 + lane * 16;\n"
        "      asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(d), \"l\"(p) : \"memory\");\n"
        "      asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(d + 512), \"l\"(p + 512) : \"memory\");\n"
        "      asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(d + 1024), \"l\"(p + 1024) : \"memory\");\n"
        "    }\n"
        "    wrn += sstride;\n"
        "  };\n"
        "  auto load_n = [&](int slot) {   // LEAN: the loop's next register unit (CP == 0) and x fragments from running pointers\n"
        "    if constexpr (CP == 0) {\n"
        "#pragma unroll\n"
        "      for (int r = 0; r < RT; r++) {\n"
        "        const uint8_t* p = wrn + r * UB;\n"
        "        wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512); wv[slot][r][2] = ldw(p + 1024);\n"
        "      }\n"
        "      wrn += sstride;\n"
        "    }\n"
        "#pragma unroll\n"
        "    for (int i = 0; i < MT; i++) {\n"
        "      const __nv_bfloat16* q = xrn + trow[i];\n"
        "      xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);\n"
        "    }\n"
        "    xrn += 64;\n"
        "  };\n")
uk = rp(uk, "      if (n + CP < nu) issue_w(n + CP);      // the slot was read into registers above",
        "      if (n + CP < nu) { if constexpr (LEAN) issue_wn(n + CP); else issue_w(n + CP); }   // the slot was read into registers above")
uk = rp(uk, "if (n + ST < nu) load(s, n + ST);", "if (n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }", 2)
uk = rp(uk, "#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) RDX(1, 1, 16, 1, 8, 8388837) RDX(2, 1, 4, 4, 8, 8438883)",
        "#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) RDX(1, 1, 16, 1, 8, 8388837) RDX(2, 1, 4, 4, 8, 8438883) RDX(1, 1, 16, 1, 8, 9007199263129829)")
assert 8388837 | (1 << 53) == 9007199263129829
s = s[:i] + uk + s[j:]
s = rp(s, "_QRD_CFG = {8: (1, 1, 16, 1, 229 | (1 << 23)), 16: (2, 1, 4, 4, 50275 | (1 << 23))}\n",
       "_QRD_CFG = {8: (1, 1, 16, 1, 229 | (1 << 23)), 16: (2, 1, 4, 4, 50275 | (1 << 23))}\n"
       "_QLEAN = int(os.environ.get(\"MUSE_QLEAN\", \"1\"))   # v362: LEAN twin of the T <= 8 qkv rd config (code bit 53; 1: T = 1 only)\n")
s = rp(s, """    MT, ST, WK, CS, code = _QRD_CFG[b]
    _uk_mod().rd_run(st[f"uk_q{b}_units"], x, out, st[f"uk_q{b}_esc"], st["uk_q_KB"], st["uk_q_base"], MT, ST, WK, CS, 1, code)""",
       """    MT, ST, WK, CS, code = _QRD_CFG[b]
    if b == 8 and (_QLEAN > 1 or (_QLEAN and T == 1)):
        code |= 1 << 53   # v362: the LEAN twin (1: T = 1 only -- ab149: d1 +0.2-0.3%, v1 full -0.4%; 2: T <= 8)
    _uk_mod().rd_run(st[f"uk_q{b}_units"], x, out, st[f"uk_q{b}_esc"], st["uk_q_KB"], st["uk_q_base"], MT, ST, WK, CS, 1, code)""")
open(out, "w").write(s)
print("wrote", out, len(s))
