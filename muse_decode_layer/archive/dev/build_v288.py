"""v288 = v287 + WSTEP8 (MoE W units in token steps of 8, one pass up to 72 tokens), selected by _MOEX bit 16.

The moe kernel's W units round each W expert's tokens per pass up to 16 / 32 / 48 / 64 and split experts above 64
tokens into equal passes (a 69-token hot expert = two N48 passes: 96 MMA columns and two decodes of its weights).
With -DWSTEP8: wgmma variants N24 / N40 / N56 / N72 are added (a 72-token tile is exactly the free half of a 36 KB
slot), WMAXN = 72, nv = max(16, round_up(ceil(ne / P), 8)), the schedule cost interpolates between the measured
variants, the W13 token-tile copy handles NV % 16 == 8, and the WCE epilogues handle an odd number of n8 tiles.
Without the flag the source compiles to the same code as v287.
usage: python dev/build_v288.py   (reads sub_v287.py, writes sub_v288.py)"""
import re

SRC, OUT = "sub_v287.py", "sub_v288.py"
s = open(SRC).read()
i0 = s.index('MOE_SRC = r"""')
i1 = s.index('"""', i0 + len('MOE_SRC = r"""'))
m = s[i0:i1]


def rep(src, old, new, cnt=1):
    n = src.count(old)
    assert n == cnt, (old[:80], n)
    return src.replace(old, new)


def wgmma_fn(n):
    nreg = n // 2
    outs = ",".join(f"%{i}" for i in range(nreg))
    a = ",".join(f"%{nreg + i}" for i in range(4))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"__device__ __forceinline__ void wgmma_n{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{{a}}}, %{nreg + 4}, 1, 1, 1, 0;\\n"\n'
            f"               : {cons}\n"
            f'               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n}}\n')


# 1. extra wgmma variants + dispatch
old_disp = """template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc);
}"""
new_disp = ("#ifdef WSTEP8\n" + "".join(wgmma_fn(n) for n in (24, 40, 56, 72)) + "#endif\n" + """template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
#ifdef WSTEP8
  else if constexpr (N == 24) wgmma_n24(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 40) wgmma_n40(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 56) wgmma_n56(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 72) wgmma_n72(d, a0, a1, a2, a3, desc);
#endif
  else wgmma_n64(d, a0, a1, a2, a3, desc);
}""")
m = rep(m, old_disp, new_disp)

# 2. tokens per W pass
m = rep(m, "constexpr int WMAXN = 64;                    // tokens per W pass",
        "#ifdef WSTEP8\nconstexpr int WMAXN = 72;                    // tokens per W pass (72 x 256 B = the slot's free half)\n"
        "static_assert(WMAXN * 256 * wkg(WMAXN) <= STAGE - wst(WMAXN), \"W token tile exceeds the slot\");\n"
        "#else\nconstexpr int WMAXN = 64;                    // tokens per W pass\n#endif")

# 3. token variant per pass
m = rep(m, "    nv = ((ne + P - 1) / P + 15) / 16 * 16;  // wgmma variants: N = 16, 32, 48, 64",
        "#ifdef WSTEP8\n    nv = max(16, ((ne + P - 1) / P + 7) / 8 * 8);  // wgmma variants: N = 16, 24, ..., 72\n"
        "#else\n    nv = ((ne + P - 1) / P + 15) / 16 * 16;  // wgmma variants: N = 16, 32, 48, 64\n#endif")

# 4. schedule cost: interpolate between the measured N16 / 32 / 48 / 64 costs (N72: +the N48 -> N64 step / 2)
m = rep(m, """__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (16 m-tiles x full K) by token variant
  return nv <= 16 ? WC16 : nv <= 32 ? WC32 : nv <= 48 ? WC48 : WC64;
}""", """__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (16 m-tiles x full K) by token variant
#ifdef WSTEP8
  return nv <= 16 ? WC16 : nv <= 24 ? (WC16 + WC32) / 2 : nv <= 32 ? WC32 : nv <= 40 ? (WC32 + WC48) / 2 : nv <= 48 ? WC48
       : nv <= 56 ? (WC48 + WC64) / 2 : nv <= 64 ? WC64 : WC64 + (WC64 - WC48) / 2;
#else
  return nv <= 16 ? WC16 : nv <= 32 ? WC32 : nv <= 48 ? WC48 : WC64;
#endif
}""")

# 5. consumer dispatch
old_sw = """    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#if !defined(WMAX_NV) || WMAX_NV > 16
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#endif
#if !defined(WMAX_NV) || WMAX_NV > 32
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#else
      default: asm volatile("trap;"); break;
#endif
    }"""
new_sw = """    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#if !defined(WMAX_NV) || WMAX_NV > 16
#ifdef WSTEP8
      case 24: run_w<24>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#endif
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#endif
#if !defined(WMAX_NV) || WMAX_NV > 32
#ifdef WSTEP8
      case 40: run_w<40>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
      case 56: run_w<56>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
      case 72: run_w<72>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#endif
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#else
      default: asm volatile("trap;"); break;
#endif
    }"""
m = rep(m, old_sw, new_sw)

# 6. W13 token-tile copy for NV % 16 == 8
old_cp = "    for (int i = 0; i < NV / 16; i++) dst[i * NCW * 32 + warp * 32 + lane] = src[i * NCW * 32 + warp * 32 + lane];"
new_cp = """#ifdef WSTEP8
    for (int i = warp * 32 + lane; i < NV * 16; i += NCW * 32) dst[i] = src[i];
#else
    for (int i = 0; i < NV / 16; i++) dst[i * NCW * 32 + warp * 32 + lane] = src[i * NCW * 32 + warp * 32 + lane];
#endif"""
m = rep(m, old_cp, new_cp)

# 7. WCE epilogues: pairs of n8 tiles -> a guard for an odd count (only instantiated when (NV / 8) is odd)
old_q = """#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {"""
new_q = """#pragma unroll
    for (int q = 0; q < 2; q++) {
      if constexpr ((NV / 8) % 2 == 1) { if (j + q >= NV / 8) break; }
#pragma unroll
      for (int h = 0; h < 2; h++) {"""
nq = m.count(old_q)
assert nq == 2, nq
m = m.replace(old_q, new_q)


# 9. the W13 epilogue stages its SwiGLU tile (NV x 256 B) in the partial-sum buffer: room for N72 (18 KB > 16 KB)
m = rep(m, "constexpr int B16_OFF = PART_OFF + NPART * NCW * 32 * 16;",
        "#ifdef WSTEP8\nconstexpr int PART_BYTES = NPART * NCW * 32 * 16 > WMAXN * 256 ? NPART * NCW * 32 * 16 : WMAXN * 256;\n"
        "constexpr int B16_OFF = PART_OFF + PART_BYTES;   // W13 epilogue tile: up to WMAXN x 256 B\n"
        "#else\nconstexpr int B16_OFF = PART_OFF + NPART * NCW * 32 * 16;\n#endif")

s = s[:i0] + m + s[i1:]

# python: _MOEX bit 16 -> -DWSTEP8 on builds with W paths; default on
old_f = """    if (x & 2) and "-DDBG_NOW" in f:
        f = f + ["-DEARLYARR"]
    return f"""
new_f = """    if (x & 2) and "-DDBG_NOW" in f:
        f = f + ["-DEARLYARR"]
    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]   # v288: W token variants in steps of 8, one pass up to 72 tokens
    return f"""
s = rep(s, old_f, new_f)
s = rep(s, '_MOEX = int(os.environ.get("MUSE_MOEX", "0"))', '_MOEX = int(os.environ.get("MUSE_MOEX", "16"))')
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
