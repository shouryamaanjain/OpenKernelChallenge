"""Patch the external WGS kernel with OKC_EARLYW = k (off unless -DOKC_EARLYW=k, k = 1..3): the weight producer issues
its first k phase-A stages as soon as the x producer has computed the CTA's stage ranges (named barrier 10, while the
consumers still gather phase A's x), instead of after the gather's join. Today the first weight TMA goes out ~9 us
into a bs-256 launch (H100 stamps: gather loads 2.8 us median, stores + xready release ~2 us): the DRAM idles for the
whole gather. Cost: the gather's x loads queue behind the SM's k x 36 KB in flight (~29 ns/KB on the H100), so k is
a knob. The rest of the producer loop (and every other role) is unchanged; it joins barrier 2 after its early stages.
usage: python tools/patch_earlyw.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#define OKC_DEBUG 0\n", "#define OKC_DEBUG 0\n#ifndef OKC_EARLYW\n#define OKC_EARLYW 0\n#endif\n"
    "#if OKC_EARLYW && defined(OKC_GATHV) && OKC_GATHV\n#error \"EARLYW: GATHV uses the weight ring as its scratch\"\n#endif\n")
# x producer: publish the ranges on barrier 10 (to the weight producer) before the CTA-wide join
rep("  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n  __syncwarp();\n",
    "  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n  __syncwarp();\n"
    "#if OKC_EARLYW\n  __threadfence_block();\n  asm volatile(\"bar.arrive 10, 64;\\n\" ::: \"memory\");  // the weight producer may start\n#endif\n")
# weight producer: resumable issue loop, first k stages before the join
i0 = src.index("__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\n")
i1 = src.index("\n}\n", i0) + 3
old_fn = src[i0:i1]
issue_start = old_fn.index("      if (n >= WGS_NS) wgs_wait(")
issue_end = old_fn.index("      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }\n") + len("      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }\n")
body = old_fn[issue_start:issue_end]  # wait for the slot, issue the stage (uses gs, j, ub, st, base, ws, n, wph)
new_fn = """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_EARLYW
  asm volatile("bar.sync 10, 64;\\n" ::: "memory");  // this CTA's stage ranges (the x producer; the gather may still run)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
#endif
  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;
  // issue stages until n == limit (resumable: pb / i / gs persist)
  auto run = [&](int limit) {
#pragma unroll 1
    for (; pb < 2; ++pb, i = 0, gs = -1) {
      const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
      if (gs < 0) gs = wgs_split(pb, g0, g1);
      const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
      const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
      for (; i < g1 - g0; ++i, ++gs, ++n) {
        if (n >= limit) return;
        if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
""" + "".join("  " + ln + "\n" for ln in body.rstrip("\n").split("\n")) + """      }
    }
  };
#if OKC_EARLYW
  if ((threadIdx.x & 31) == 0) run(OKC_EARLYW);
  __syncwarp();
  WS_JOIN();  // (this warp's part of the CTA-wide join, after its early stages)
  if ((threadIdx.x & 31) != 0) return;
#endif
  run(0x7fffffff);
}
"""
xf = "#if OKC_XFAST" in old_fn
if xf:  # keep the XFAST producer as is (EARLYW is the non-XFAST variant)
    new_fn = ("#if OKC_XFAST\n" + old_fn + "#else\n" + new_fn + "#endif\n")
    src = src.replace("#ifndef OKC_EARLYW\n#define OKC_EARLYW 0\n#endif\n",
                      "#ifndef OKC_EARLYW\n#define OKC_EARLYW 0\n#endif\n#if OKC_EARLYW && defined(OKC_XFAST) && OKC_XFAST\n#error \"EARLYW and XFAST\"\n#endif\n")
assert src.count(old_fn) == 1
src = src.replace(old_fn, new_fn)
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
