"""v372 = v369 + HSB: the attention session's v467 hidden-sort extensions ported into the layer's attn_kernel (their code,
sub_v467.py): runtime hsu (tiles streamed in position order before the sorted ones, bits 36-39), the fast sorter (bit 44:
one L2 bulk prefetch of the chunk's page-table slice + 16-byte grouped loads, branch-free smem atomics) and HS_BIG (bit 27:
hidden sort for chunks above HS_MAXN, i.e. decode 32 full). Their H200 official: d32f -4.4 us. Knob _A_HSORT 1 (on) with
_A_HSBIG / _A_HSFAST / _A_HSU 12.
usage: python3 dev/build_v372.py sub_v369.py sub_v372.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()
i = s.index('ATTN_SRC = r"""')
j = s.index('"""', i + 14)
a = s[i:j]


def rp(t, old, new, cnt=1):
    n = t.count(old)
    assert n == cnt, (old[:100], n)
    return t.replace(old, new)


# Params field + keep-alive asm operand
fld = [l for l in a.splitlines() if "int sortn;" in l and "q_len 1 full attention" in l]
assert len(fld) >= 1
a = a.replace(fld[0], fld[0] + "\n  int hsu;           // v372 (their v467): hidden sort tiles in position order first; bit 8: fast sorter", 1)
a = rp(a, '"r"(p.sortn), "r"(p.bshift), "r"(chunk));', '"r"(p.sortn), "r"(p.bshift), "r"(p.hsu), "r"(chunk));', a.count('"r"(p.sortn), "r"(p.bshift), "r"(chunk));'))
# sorter
a = rp(a, """if (tid >= NTHR) {   // ---- hidden sort: bucket-sort the chunk's entries [HSU * TILE, ns) into sbuf (warp-private counts)""",
       """if (tid >= NTHR) {   // ---- hidden sort: bucket-sort the chunk's entries [hsu * TILE, ns) into sbuf (warp-private counts)""")
a = rp(a, """      const int p0_ = q * chunk;
      int nt = (chunk + TILE - 1) / TILE;
      const int p1_ = min(p0_ + chunk, s + L);""",
       """      const int p0_ = q * chunk;
      const int hsu = p.hsu & 255;
      const bool fasts = (p.hsu >> 8) & 1;
      int nt = (chunk + TILE - 1) / TILE;
      if (fasts && st == 0) {   // the chunk's sortable entries into L2 while the length is in flight (one bulk prefetch)
        const int lo = min(p0_ + hsu * TILE, maxpos_), hi = min(p0_ + nt * TILE, maxpos_);
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(ptab + lo) & ~(uintptr_t)15, a1 = reinterpret_cast<uintptr_t>(ptab + hi) & ~(uintptr_t)15;
        if (a1 > a0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\\n" :: "l"(a0), "r"((uint32_t)(a1 - a0)) : "memory");
      }
      const int p1_ = min(p0_ + chunk, s + L);""")
a = rp(a, """      const int k0 = min(HSU * TILE, ns);""", """      const int k0 = min(hsu * TILE, ns);""")
a = rp(a, """      const int bsh = p.bshift;
      #pragma unroll 8
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        atomicAdd(&hs[(pos < maxpos_ ? __ldg(ptab + pos) : 0) >> bsh], 1);
      }""", """      const int bsh = p.bshift;
      // entries ptab[glo, ghi): 16-byte groups over the aligned middle [ga, gb), singles for the head and tail
      const int glo = p0_ + k0, ghi = p0_ + ns;
      const int mis = (int)((reinterpret_cast<uintptr_t>(ptab) >> 2) & 3);
      const int ga = min(ghi, glo + ((4 - ((glo + mis) & 3)) & 3)), gb = max(ga, ghi - ((ghi + mis) & 3));
      const int4* p4 = reinterpret_cast<const int4*>(ptab + ga);
      const int n4 = (gb - ga) >> 2;
      if (fasts) {
        for (int g = glo + st; g < ga; g += NTHR) atomicAdd(&hs[__ldg(ptab + g) >> bsh], 1);
        for (int g = gb + st; g < ghi; g += NTHR) atomicAdd(&hs[__ldg(ptab + g) >> bsh], 1);
        #pragma unroll 1
        for (int u0 = st; u0 < n4; u0 += 8 * NTHR) {
          int4 v[8];
          #pragma unroll
          for (int i = 0; i < 8; i++) v[i] = (u0 + i * NTHR < n4) ? __ldg(p4 + u0 + i * NTHR) : make_int4(-1, -1, -1, -1);
          #pragma unroll
          for (int i = 0; i < 8; i++) {
            const bool ok = v[i].x >= 0;
            atomicAdd(&hs[ok ? (v[i].x >> bsh) : lane], ok ? 1 : 0); atomicAdd(&hs[ok ? (v[i].y >> bsh) : lane], ok ? 1 : 0);
            atomicAdd(&hs[ok ? (v[i].z >> bsh) : lane], ok ? 1 : 0); atomicAdd(&hs[ok ? (v[i].w >> bsh) : lane], ok ? 1 : 0);
          }
        }
      } else {
        #pragma unroll 8
        for (int kk = k0 + st; kk < ns; kk += NTHR) {
          const int pos = p0_ + kk;
          atomicAdd(&hs[(pos < maxpos_ ? __ldg(ptab + pos) : 0) >> bsh], 1);
        }
      }""")
a = rp(a, """      #pragma unroll 8
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        const int e = pos < maxpos_ ? __ldg(ptab + pos) : 0;
        sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e;
      }""", """      if (fasts) {
        for (int g = glo + st; g < ga; g += NTHR) { const int e = __ldg(ptab + g); sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e; }
        for (int g = gb + st; g < ghi; g += NTHR) { const int e = __ldg(ptab + g); sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e; }
        #pragma unroll 1
        for (int u0 = st; u0 < n4; u0 += 8 * NTHR) {
          int4 v[8];
          #pragma unroll
          for (int i = 0; i < 8; i++) v[i] = (u0 + i * NTHR < n4) ? __ldg(p4 + u0 + i * NTHR) : make_int4(-1, -1, -1, -1);
          int r[32];
          #pragma unroll
          for (int i = 0; i < 8; i++) {
            const bool ok = v[i].x >= 0;
            r[4 * i] = atomicAdd(&hs[ok ? (v[i].x >> bsh) : lane], ok ? 1 : 0); r[4 * i + 1] = atomicAdd(&hs[ok ? (v[i].y >> bsh) : lane], ok ? 1 : 0);
            r[4 * i + 2] = atomicAdd(&hs[ok ? (v[i].z >> bsh) : lane], ok ? 1 : 0); r[4 * i + 3] = atomicAdd(&hs[ok ? (v[i].w >> bsh) : lane], ok ? 1 : 0);
          }
          #pragma unroll
          for (int i = 0; i < 8; i++)
            if (v[i].x >= 0) { sbuf_[r[4 * i]] = v[i].x; sbuf_[r[4 * i + 1]] = v[i].y; sbuf_[r[4 * i + 2]] = v[i].z; sbuf_[r[4 * i + 3]] = v[i].w; }
        }
      } else {
        #pragma unroll 8
        for (int kk = k0 + st; kk < ns; kk += NTHR) {
          const int pos = p0_ + kk;
          const int e = pos < maxpos_ ? __ldg(ptab + pos) : 0;
          sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e;
        }
      }""")
a = rp(a, """else if (HS && it + 2 * STAGES - 1 >= HSU) {""", """else if (HS && it + 2 * STAGES - 1 >= (p.hsu & 255)) {""")
a = rp(a, """if (it + 2 * STAGES - 1 == HSU && HSU < ntiles) named_bar(14, 2 * NTHR);""",
       """if (it + 2 * STAGES - 1 == (p.hsu & 255) && (p.hsu & 255) < ntiles) named_bar(14, 2 * NTHR);""")
# host: hsu + HS_BIG dispatch
a = rp(a, """const int64_t tp = k_cache.size(0); int sh = 0; while ((tp >> sh) >= (l1s == 3 ? 256 : 32)) sh++; p.bshift = sh;""",
       """const int64_t tp = k_cache.size(0); int sh = 0; while ((tp >> sh) >= (l1s == 3 ? 256 : 32)) sh++; p.bshift = sh;
    p.hsu = (((pt_prefetch >> 36) & 15) ? max(8, 4 * (int)((pt_prefetch >> 36) & 15)) : HSU) | (((pt_prefetch >> 44) & 1) ? 256 : 0);   // v372""")
a = rp(a, """if (l1st == 3 && p.sortn > 0 && p.sortn <= HS_MAXN && page_shift == 0 && (pt_prefetch & 67108864)) {   // hidden sort (bit 26)""",
       """if (l1st == 3 && p.sortn > 0 && (p.sortn <= HS_MAXN || ((pt_prefetch >> 27) & 1)) && page_shift == 0 && (pt_prefetch & 67108864)) {   // hidden sort (bit 26; v372 bit 27: any chunk)""")
s = s[:i] + a + s[j:]
s = s.replace('_ATTN_NAME = "muse_layer_v287_attn"', '_ATTN_NAME = "muse_layer_v372_attn"', 1)
s = s.replace("""                         | (67108864 if (L == 1 and not window and _A_HSORT) else 0)""",
              """                         | (67108864 if (L == 1 and not window and _A_HSORT) else 0)
                         | (((1 << 27) * _A_HSBIG + (1 << 44) * _A_HSFAST + (((_A_HSU // 4) & 15) << 36)) if (L == 1 and not window and _A_HSORT) else 0)""", 1)
s = s.replace('_A_HSORT = int(os.environ.get("MUSE_A_HSORT", "0"))', '_A_HSORT = int(os.environ.get("MUSE_A_HSORT", "1"))   # v372: on (their v467 sorter)\n_A_HSBIG = int(os.environ.get("MUSE_A_HSBIG", "1"))\n_A_HSFAST = int(os.environ.get("MUSE_A_HSFAST", "1"))\n_A_HSU = int(os.environ.get("MUSE_A_HSU", "12"))\n_A_HSORT_OLD = 0', 1)
# v372: decode full on attn_kernel + hidden sort + SHALLOW_L1 (their config) only where the sort runs and was measured
# good (sortn > 0: 2048 <= chunk entries <= 12288 fitting the 3-stage ring; page 1; B >= 2; clusters of <= 2 CTAs:
# B 31 at (2, 4) ran +23% on the H100); everything else stays on A7
old_c = "    chunk = -(-max_pages * ps // (Ka * Ca)) if not window else 0"
assert s.count(old_c) == 1
s = s.replace(old_c, old_c + """
    hs_ok = bool(_A_HSORT and L == 1 and not window and B >= 2 and ps == 1 and Ca <= 2)   # v372
    if hs_ok:
        n_ = -(-chunk // 64) * 64
        hs_ok = 2048 <= n_ <= 12288 and (n_ + 4) * 4 <= 3 * 64 * 256 - 16 * 128""")
old_g = "    if _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512:   # v315 / v318"
assert s.count(old_g) == 1
s = s.replace(old_g, "    if _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok:   # v315 / v318 / v372")
old_sh = "                         | (1024 if (L == 1 and not window and _A_SHALLOW_L1) else 0)"
assert s.count(old_sh) == 1
s = s.replace(old_sh, "                         | (1024 if (L == 1 and not window and (_A_SHALLOW_L1 or hs_ok)) else 0)   # v372: HS needs l1st 3")
old_hs = """                         | (((1 << 27) * _A_HSBIG + (1 << 44) * _A_HSFAST + (((_A_HSU // 4) & 15) << 36)) if (L == 1 and not window and _A_HSORT) else 0)"""
assert s.count(old_hs) == 1
s = s.replace(old_hs, """                         | (((1 << 27) * _A_HSBIG + (1 << 44) * _A_HSFAST + (((_A_HSU // 4) & 15) << 36)) if (L == 1 and not window and _A_HSORT and hs_ok) else 0)""")
old_b23 = "                         | (8388608 if (L == 1 and not window and (_A_SORT_L1 or _A_HSORT)) else 0)"
assert s.count(old_b23) == 1
s = s.replace(old_b23, "                         | (8388608 if (L == 1 and not window and (_A_SORT_L1 or hs_ok)) else 0)")
old_b26 = "                         | (67108864 if (L == 1 and not window and _A_HSORT) else 0)"
assert s.count(old_b26) == 1
s = s.replace(old_b26, "                         | (67108864 if (L == 1 and not window and hs_ok) else 0)")
old_k = "_A_HSORT_OLD = 0"
assert s.count(old_k) == 1
s = s.replace(old_k, "")
open(out, "w").write(s)
print("wrote", out, len(s))
