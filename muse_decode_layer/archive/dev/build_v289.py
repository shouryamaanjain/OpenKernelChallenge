"""v289 = v288 + attention split fix: q_len 8 shapes outside attn8q (batch 11, 13, 14, 22-25, ...) could pick C = 1
(one CTA per cluster owning all 128 query rows), whose shared memory exceeds the limit -> "attention launch: invalid
argument" (v274r too). _sib_split now prefers clusters of >= 2 CTAs for q_len > 1 and falls back to C = 1 only when no
cluster size fits.
usage: python dev/build_v289.py   (reads sub_v288.py, writes sub_v289.py)"""
SRC, OUT = "sub_v288.py", "sub_v289.py"
s = open(SRC).read()
old = """    best = (0, 1, 1)
    for c in (16, 8, 4, 2, 1):
        if c > per:
            continue
        k = min(per // c, _A_MAX_CLUSTERS[c] * per_sm // 2 // units, 16)
        if k >= 1 and k * c > best[0]:
            best = (k * c, k, c)
    return best[1], best[2]"""
new = """    best = (0, 1, 1)
    for c in ((16, 8, 4, 2, 1) if length == 1 else (16, 8, 4, 2)):   # v289: q_len 8 at C = 1 exceeds shared memory
        if c > per:
            continue
        k = min(per // c, _A_MAX_CLUSTERS[c] * per_sm // 2 // units, 16)
        if k >= 1 and k * c > best[0]:
            best = (k * c, k, c)
    if best[0] == 0 and length != 1:
        best = (2, 1, 2)
    return best[1], best[2]"""
assert s.count(old) == 1
s = s.replace(old, new)
# v289: T up to 512 per MoE launch (nearby shapes such as batch 33-64 x q_len 8): the per-route buffers and the padding
# scratch row were sized for 256 tokens (T = 264 overflowed into NaN); the kernel's own limit is MAXM_N = 512.
old2 = "constexpr int ZSCR = 256 * TOPK;             // layer: scratch inter / zbuf row for padding columns (M <= 256)"
assert s.count(old2) == 1
s = s.replace(old2, "constexpr int ZSCR = MAXM * TOPK;            // layer: scratch inter / zbuf row for padding columns (M <= MAXM)")
assert s.count("SIB_MAX_M = 256\n") == 1
s = s.replace("SIB_MAX_M = 256\n", "SIB_MAX_M = 512   # v289: MoE buffers for up to 512 tokens per launch (the kernel's MAXM_N)\n")
# v289: the q_len 8 kernels that store per-cluster partials in gpart (attn8, attn8w, attn8v, attn8h) never cleared them,
# but the red.add kernels (q_len 1 attn_kernel, attn8q, attn8g, attn8g3) assume gpart is zero at rest: e.g. batch 5 q_len 8
# full followed by batch 5 q_len 1 full gave an 18% error. The last arriver now zeroes the partials it merged.
old3 = "DEVI Part4 merge_global(const float* gp0, size_t kstride, int K, int d4) {"
assert s.count(old3) == 1
s = s.replace(old3, """DEVI void zero_global(const float* gp0, size_t kstride, int K, int d4) {   // v289: restore gpart's zero-at-rest
  for (int k = 0; k < K; k++) {
    float* r = const_cast<float*>(gp0) + k * kstride;
    reinterpret_cast<float4*>(r)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (d4 == 0) { r[64] = 0.f; r[65] = 0.f; }
  }
}
""" + old3)
old4 = "    const Part4 a = merge_global(gp0, (size_t)ROWS * PSTR, p.K, d4);\n"
assert s.count(old4) == 4, s.count(old4)
s = s.replace(old4, old4 + "    __syncwarp();\n    if (act) zero_global(gp0, (size_t)ROWS * PSTR, p.K, d4);   // v289: gpart zero at rest\n")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
