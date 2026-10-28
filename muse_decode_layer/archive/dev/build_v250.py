"""v250 = v209 + moe8 early first stages (knob _M8ETMA, grid bit 41 -> p.etma): at T <= 8 (not fused / hybrid) every
consumer warp loads its K piece of ALL T token rows (token column g = token g, natural order) right after the PDL wait,
and right after the unit tables (__syncthreads) warp 0's lane 0 issues the cluster's first unit's first NSLOT W13 stages
itself; the producer skips those issues. The consumers permute the early rows into unit 0's token order (shuffles) after
the cluster wait instead of loading them. Why: the H100 in-layer stamps (dev/m8il_local.py) put the first TMA ~2.3-2.6 us
after the tables, ~1.8 us of it the producer's cold code path (sequential 128-B i-cache misses under the start-up DRAM
burst: M8T(55) -> loop head 0.9 us for 23 straight-line instructions) and the rest the bar-6 handshake that orders the
consumers' first token-row loads before any weight TMA (a load queues behind the SM's in-flight TMA bytes). The early
rows keep that order: they go out right after the PDL wait, before the tables. usage: python build_v250.py src.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:90], n)
    s = s.replace(old, new)


# Params: etma flag (grid bit 41)
rep("  int warm;   // grid bit 40: dry W2 pass before the first stage (instruction warming)\n};",
    "  int warm;   // grid bit 40: dry W2 pass before the first stage (instruction warming)\n"
    "  int etma;   // grid bit 41: T <= 8 early token rows + first stages issued by the table warp (v250)\n};")
rep("  p.warm = (int)((grid >> 40) & 0x1);     // grid bit 40: dry W2 pass (instruction warming)\n",
    "  p.warm = (int)((grid >> 40) & 0x1);     // grid bit 40: dry W2 pass (instruction warming)\n"
    "  p.etma = (int)((grid >> 41) & 0x1);     // grid bit 41: early token rows + first stages (v250)\n")

# early token rows: runtime, all T <= 8 tokens in natural order (replaces the compiled-out M8_EARLYBQ block)
old_eb = s[s.index("#ifdef M8_EARLYBQ\n  // T = 1 (not fused / hybrid)"):s.index("  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + XS_OFF);")]
new_eb = r"""  // v250 (p.etma): T <= 8 (not fused / hybrid): every consumer warp loads its K piece of all T token rows now (token
  // column g = token g; permuted into unit 0's order after the tables), before any weight TMA of this SM: the table
  // warp then issues the first stages right after the tables, without the bar-6 handshake on the producer's path
  const bool early_bq = p.etma && p.T <= MAXT && !fused && p.amax == 0;
  if (early_bq && warp < NCW) {
    const int gt = lane >> 2;
    const __nv_bfloat16* src = p.x + (size_t)(gt < p.T ? gt : 0) * HD + warp * KPW + 16 * (lane & 3);
#pragma unroll
    for (int jj = 0; jj < JPW; jj++)
#pragma unroll
      for (int hh = 0; hh < 2; hh++)
        asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
                     "@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
                     : "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)
                     : "l"(src + jj * 64 + 8 * hh), "r"((unsigned)(gt < p.T)));
  }
"""
s = s.replace(old_eb, new_eb)
assert "const bool early_bq = false;" not in s

# first NSLOT stages from the table warp, right after the tables
rep("""  __syncthreads();
  M8T(2);
  const int U = S.U, E = S.E, Dg = dyn_groups(E, U, ncl, p.dynpct), Gs = 64 * E - Dg, ns = S.ns;
""", """  __syncthreads();
  M8T(2);
  const int U = S.U, E = S.E, Dg = dyn_groups(E, U, ncl, p.dynpct), Gs = 64 * E - Dg, ns = S.ns;
  // v250: the first unit's first NSLOT W13 stages, issued by the table warp (its code is hot; every consumer's early
  // token rows went out before the __syncthreads above); the producer skips these issues
  const int npre = (early_bq && Dg == 0 && ns > 0) ? NSLOT : 0;
  if (npre > 0 && warp == 0 && lane == 0) {
    const int ui = S.ul[0], e = ui & 255, q = (ui >> 8) & 255;
    const uint64_t pol = l2_evict_first();   // T <= 8: every unit is its quad's last chunk
    const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
#pragma unroll
    for (int i = 0; i < NSLOT; i++) {
#ifdef M8_NOLOAD
      mbar_arrive(bars_s + i * 8);
#else
      mbar_expect_tx(bars_s + i * 8, STAGE);
      tma_load_ef(ring_s + i * STAGE, b13 + (size_t)i * STAGE, STAGE, bars_s + i * 8, pol);
#endif
    }
    M8T(49);
  }
""")
# producer: skip the pre-issued stages
rep("""      auto issue = [&](const uint8_t* src) {
        const int slot = n % NSLOT;""", """      auto issue = [&](const uint8_t* src) {
        if (n < npre) { n++; return; }   // issued by the table warp (v250)
        const int slot = n % NSLOT;""")
# consumers: permute the early rows into unit 0's token order (T > 1) instead of loading them
rep("""    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    M8T(52);
""", """    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    M8T(52);
    const int u0p = (early_bq && p.T > 1) ? getu(0) : UL_END;
    if (u0p != UL_END) {   // v250: column g <- token S.tok[e][g] of unit 0's expert (zero past its count)
      const int e0 = u0p & 255;
      const bool v0 = g < S.ntok[e0];
      const int srcl = 4 * (v0 ? (int)S.tok[e0][g] : 0) + c;
#pragma unroll
      for (int jj = 0; jj < JPW; jj++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          uint4& b = bq[jj][hh];
          b.x = __shfl_sync(FULL, b.x, srcl); b.y = __shfl_sync(FULL, b.y, srcl);
          b.z = __shfl_sync(FULL, b.z, srcl); b.w = __shfl_sync(FULL, b.w, srcl);
          if (!v0) b = make_uint4(0u, 0u, 0u, 0u);
        }
    }
""")
# layer knob + grid bit 41 on every moe8_run call
rep("_M8WARM = int(os.environ.get(\"MUSE_M8WARM\", \"1\"))   # moe8: dry W2 pass before the first stage (instruction warming)\n",
    "_M8WARM = int(os.environ.get(\"MUSE_M8WARM\", \"1\"))   # moe8: dry W2 pass before the first stage (instruction warming)\n"
    "_M8ETMA = int(os.environ.get(\"MUSE_M8ETMA\", \"1\"))   # moe8 T <= 8: early token rows + first stages from the table warp (v250)\n")
n0 = s.count("(_M8WARM << 40)")
assert n0 >= 3, n0
s = s.replace("(_M8WARM << 40)", "(_M8WARM << 40) | (_M8ETMA << 41)")
s = re.sub(r'"muse_layer_v209(_attn|_moe|_m8|_uk)?"', lambda m: f'"muse_layer_v250{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "moe8_run sites", n0)
