# Build <dst> = <src> + BQ (rd code bit 24 -> OPT 128; the old AB_NOMMA probe ablation is retired): balanced qkv for
# m <= 8 on 132 CTAs instead of 144 (no SM holds two CTAs). CTA c keeps main strip c (8 units per warp, as before) and
# takes piece c / 12 (of 11) of extra strip 132 + c % 12: k-blocks [p 128 / 11, (p + 1) 128 / 11), one unit per warp
# (warps < piece length), loaded first and computed before the main loop into its own accumulator; the main warps
# hand it to the side warp (SWE) through shared memory + named barrier 7 (arrive only). The side warp sums the piece,
# adds its escape corrections (records after the main ones, same format), red.adds it into an FP32 scratch row block
# of the strip, fences and bumps the strip's counter; the 11th contributor of a call converts the strip to BF16,
# stores it and re-zeroes the scratch. Every fence / atomic is on the side warp, off the main warps' path.
# Requires SWE (side warp), MT = 1, RT = WR = S = 1, KUC = 8 (K = 8192), N = 144 strips (qkv_gate).
#   python3 scratch/runs31/mk_sub_bq.py <src.py> <dst.py> <module> [--probe]
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
PROBE = '--probe' in sys.argv
src = open(SRC).read()
BQB = 1 << 24


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


a = src.index('namespace rd {')
b = src.index('}  // namespace rd', a)
rd = src[a:b]


def rsub(old, new, cnt=1):
    global rd
    assert rd.count(old) == cnt, (rd.count(old), old[:120])
    rd = rd.replace(old, new)


rsub('''  constexpr bool AB_NOMMA = OPT & 128, AB_NODEC = OPT & 256, AB_NOX = OPT & 512;   // probe ablations''',
     '''  constexpr bool AB_NOMMA = false, AB_NODEC = OPT & 256, AB_NOX = OPT & 512;   // probe ablations (OPT 128 = BQ)
  // OPT 128 (code bit 24, BQ): 144 strips on 132 CTAs, the 12 extra strips in 11 k-block pieces (see mk_sub_bq.py)
  constexpr bool BQ = OPT & 128;''')
rsub('''  static_assert(!SWE || (VE && !VEI && !VEP && !RS && !MWX && !MINI && RT == 1 && NI <= NW * 32), "SWE: plain VE, RT 1");''',
     '''  static_assert(!SWE || (VE && !VEI && !VEP && !RS && !MWX && !MINI && RT == 1 && NI <= NW * 32), "SWE: plain VE, RT 1");
  static_assert(!BQ || (VE && !VEI && !RS && !MINI && !MWX && RT == 1 && WR == 1 && S == 1 && D9 && KUC > 0 && !F11 && !EH && !XJ && MT <= 2), "BQ: VE records, MT <= 2, KUC");''')
rsub('''  const bool mw = (MWX && warp >= NW) || (SWE && warp == NW);   // MW: a mini warp; SWE: the side warp (no main units)''',
     '''  const bool mw = (MWX && warp >= NW) || (SWE && warp == NW) || (BQ && warp == NW + (SWE ? 1 : 0));   // MW: a mini warp; SWE: the side warp; BQ: the combine warp (no main units)''')
# extra-unit loads: before the prologue (first requests of the warp)
rsub('''  if constexpr (XF) {
    LAYER_WAIT(); LAYER_TRIGGER();''',
     '''  // BQ: extra strip 132 + c % 12, piece c / 12 of 11 = k-blocks [bq_kb, bq_kb + bq_len); warp w < bq_len takes k-block
  // bq_kb + w (its unit sits after the main stream: [KUC][G][UB] main, then [G][UB], one per warp)
  const int bq_e = (int)blockIdx.x % 12, bq_p = (int)blockIdx.x / 12;
  const int bq_kb = (bq_p * KB) / 11, bq_len = ((bq_p + 1) * KB) / 11 - bq_kb;
  const bool bq_has = BQ && !mw && warp < bq_len;
  uint4 bqw[BQ ? 3 : 1], bqx[BQ ? MT : 1][2];
  if constexpr (BQ) {
    if (bq_has) {
      const uint8_t* p = w + (size_t)KUC * sstride + ((size_t)blockIdx.x * NW + warp) * UB + lane * 16;
      bqw[0] = ldw(p); bqw[1] = ldw(p + 512); bqw[2] = ldw(p + 1024);
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const __nv_bfloat16* q = x + (size_t)(bq_kb + warp) * 64 + cc * 16 + trow[i];
        bqx[i][0] = ldx(q); bqx[i][1] = ldx(q + 8);
      }
    }
  }
  if constexpr (XF) {
    LAYER_WAIT(); LAYER_TRIGGER();''')
# extra-unit compute: right after the accumulators are set up (the main prologue loads are in flight)
rsub('''  float accm[4] = {0.f, 0.f, 0.f, 0.f};              // MINI: D[token g (+ 8)][mini row 2 cc (+ 1)]''',
     '''  float accm[4] = {0.f, 0.f, 0.f, 0.f};              // MINI: D[token g (+ 8)][mini row 2 cc (+ 1)]
  if constexpr (BQ) {
    if (!mw) {
      float accx[MT][4];
#pragma unroll
      for (int i = 0; i < MT; i++) accx[i][0] = accx[i][1] = accx[i][2] = accx[i][3] = 0.f;
      if (bq_has) {
        const uint32_t lg[4] = {bqw[0].x, bqw[0].y, bqw[0].z, bqw[0].w}, lg8[4] = {bqw[1].x, bqw[1].y, bqw[1].z, bqw[1].w};
        const uint32_t cw[4] = {bqw[2].x, bqw[2].y, bqw[2].z, bqw[2].w};

#pragma unroll
        for (int st = 0; st < 4; st++) {
          const uint32_t hg = (cw[st] & 0x87878787u) + base4, hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
          const uint32_t ax[4] = {prmt(lg[st], hg, 0x5140), prmt(lg8[st], hg8, 0x5140), prmt(lg[st], hg, 0x7362), prmt(lg8[st], hg8, 0x7362)};
#pragma unroll
          for (int i = 0; i < MT; i++) {
            const uint32_t xb[8] = {bqx[i][0].x, bqx[i][0].y, bqx[i][0].z, bqx[i][0].w, bqx[i][1].x, bqx[i][1].y, bqx[i][1].z, bqx[i][1].w};
            mma16816(accx[i], ax, xb[2 * st], xb[2 * st + 1]);
          }
        }
      }
      float4* bqs = (float4*)((char*)red + smem_bytes(MT, WK, S, RT, CP, WR, OPT));
#pragma unroll
      for (int i = 0; i < MT; i++) bqs[(warp * MT + i) * 32 + lane] = make_float4(accx[i][0], accx[i][1], accx[i][2], accx[i][3]);
      asm volatile("bar.arrive 7, %0;" :: "n"((NW + 1) * 32) : "memory");
    }
  }''')
# side warp: the combine first (its inputs are ready early), then the main SWE pass
rsub('''  if constexpr (SWE) {
#ifdef RD_ER4
    if (mw) {''',
     '''  if constexpr (BQ) {
#ifdef RD_ER4
    if (warp == NW + (SWE ? 1 : 0)) {   // BQ warp: combine of the CTA's extra-strip piece (in parallel with the SWE side warp)
      constexpr int SWT = MT * 8;
      float* sxs = (float*)((char*)red + smem_bytes(MT, WK, S, RT, CP, WR, OPT) + NW * MT * 32 * 16);   // [32][SWT] staged x
      int* srow = (int*)(sxs + 32 * SWT);
      float* sw_ = (float*)(srow + 32);
      float* snv = sw_ + 32;
      uint32_t bq_rec = 0xFFFFFFFFu;
      asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(bq_rec) : "l"(esc + (size_t)gridDim.x * NW * RD_ESR + (size_t)blockIdx.x * 32 + lane));
      unsigned short bqxs[SWT];
#pragma unroll
      for (int t = 0; t < SWT; t++) {
        bqxs[t] = 0;
        if (bq_rec != 0xFFFFFFFFu && t < m)
          asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(bqxs[t]) : "l"(x + (size_t)t * K + bq_kb * 64 + (int)((bq_rec >> 4) & 1023u)));
      }
      {
        asm volatile("bar.sync 7, %0;" :: "n"((NW + 1) * 32) : "memory");
        const float4* bqs = (const float4*)((const char*)red + smem_bytes(MT, WK, S, RT, CP, WR, OPT));
        float4 sxv[MT];   // n-tile i, lane g 4 + cc: rows g / g + 8, tokens 8 i + 2 cc / + 1
#pragma unroll
        for (int i = 0; i < MT; i++) {
          sxv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int q = 0; q < bq_len; q++) { const float4 u = bqs[(q * MT + i) * 32 + lane]; sxv[i].x += u.x; sxv[i].y += u.y; sxv[i].z += u.z; sxv[i].w += u.w; }
        }
        // the piece's escape records (32 slots per CTA after the main records; k from the piece's first column)
        const uint32_t* xrec = esc + (size_t)gridDim.x * NW * RD_ESR;
        const uint32_t rec = bq_rec;
        const int nrec = __popc(__ballot_sync(0xffffffffu, rec != 0xFFFFFFFFu));   // lanes 0 .. nrec - 1
        if (nrec > 0) {
          const uint32_t b7x = base4 & 0x7Fu;
          if (rec != 0xFFFFFFFFu) {
            const uint32_t hb = (rec >> 14) & 0xFFu, lb = (rec >> 22) & 0xFFu;
#pragma unroll
            for (int t = 0; t < SWT; t++) sxs[lane * SWT + t] = __uint_as_float((uint32_t)bqxs[t] << 16);
            srow[lane] = (int)(rec & 15u);
            sw_[lane] = __uint_as_float(((hb << 8) | lb) << 16);
            snv[lane] = __uint_as_float(((((hb & 0x80u) ^ 0x80u) << 8) | (b7x << 8) | lb) << 16);
          }
          __syncwarp();
          for (int j = 0; j < nrec; j++) {
            const int rw = srow[j];
            if (rw == g || rw == g + 8) {
#pragma unroll
              for (int i = 0; i < MT; i++) {
                const float x0 = sxs[j * SWT + 8 * i + 2 * cc], x1 = sxs[j * SWT + 8 * i + 2 * cc + 1];
                if (rw == g) { sxv[i].x += x0 * snv[j]; sxv[i].x += x0 * sw_[j]; sxv[i].y += x1 * snv[j]; sxv[i].y += x1 * sw_[j]; }
                else { sxv[i].z += x0 * snv[j]; sxv[i].z += x0 * sw_[j]; sxv[i].w += x1 * snv[j]; sxv[i].w += x1 * sw_[j]; }
              }
            }
          }
          __syncwarp();
        }
        // 64-bit words [12 strips][16 rows][16 tokens]: count (bits 56-63) + biased fixed-point sum (40 fractional bits,
        // bias 2^51 per contribution). One atom.add per element; the contributor that gets count 10 back holds the full
        // sum (no fence, no counter, no re-read), converts, stores, and re-zeroes the word for the next call. Integer adds:
        // exact and independent of the order (2^-40 resolution).
        unsigned long long* scr = (unsigned long long*)(xrec + (size_t)gridDim.x * 32) + bq_e * 256;
        const int row0 = (int)(gridDim.x + bq_e) * 16;
        unsigned long long olds[MT][4], adds[MT][4];
#pragma unroll
        for (int i = 0; i < MT; i++) {   // all atomics first (independent: one round trip for the warp)
          const float vv[4] = {sxv[i].x, sxv[i].y, sxv[i].z, sxv[i].w};
#pragma unroll
          for (int c4 = 0; c4 < 4; c4++) {
            const int r_ = g + ((c4 >> 1) << 3), t_ = 8 * i + 2 * cc + (c4 & 1);
            olds[i][c4] = 0ull;
            adds[i][c4] = (1ull << 56) + (unsigned long long)(__double2ll_rn((double)vv[c4] * 1099511627776.0) + (1ll << 51));   // 2^40
            if (t_ < m) asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(olds[i][c4]) : "l"(scr + r_ * 16 + t_), "l"(adds[i][c4]));
          }
        }
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int c4 = 0; c4 < 4; c4++) {
            const int r_ = g + ((c4 >> 1) << 3), t_ = 8 * i + 2 * cc + (c4 & 1);
            if (t_ < m && (olds[i][c4] >> 56) == 10ull) {   // the 11th contribution: old holds the other ten
              const long long tot = (long long)((olds[i][c4] & ((1ull << 56) - 1)) + (adds[i][c4] & ((1ull << 56) - 1))) - 11ll * (1ll << 51);
              const float v_ = (float)((double)tot * 9.094947017729282e-13);   // 2^-40
              out[(size_t)t_ * N + row0 + r_] = __float2bfloat16_rn(ALN ? v_ * osc : v_);
              asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(scr + r_ * 16 + t_), "l"(0ull) : "memory");
            }
          }
        __syncwarp();
      }
    }
#endif
  }
  if constexpr (SWE) {
#ifdef RD_ER4
    if (mw && warp == NW) {''')
src = src[:a] + rd + src[b:]
sub1('''__global__ void __launch_bounds__(WR * WK * 32 + ((OPT & 4194304) ? 64 : 0) + ((OPT & 8388608) ? 32 : 0), OB) kern(''',
     '''__global__ void __launch_bounds__(WR * WK * 32 + ((OPT & 4194304) ? 64 : 0) + ((OPT & 8388608) ? 32 : 0) + ((OPT & 128) ? 32 : 0), OB) kern(''')
# rd_run: 132 CTAs and the hand-off area for BQ
sub1('''    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_) + ((opt_ & (2048 | 16384)) ? wk * wr_ * (2048 + rs) : 0) + ((opt_ & 4194304) ? 2 * (int)(KB / 16) * 1536 : 0); \\''',
     '''    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_) + ((opt_ & (2048 | 16384)) ? wk * wr_ * (2048 + rs) : 0) + ((opt_ & 4194304) ? 2 * (int)(KB / 16) * 1536 : 0) + ((opt_ & 128) ? wk * mt * 32 * 16 + 2560 : 0); \\''')
sub1('''    const int strips_ = (opt_ & (2097152 | 4194304)) ? N / 18 : strips;   /* MINI / MW: 18 rows per CTA */       \\''',
     '''    const int strips_ = (opt_ & (2097152 | 4194304)) ? N / 18 : (opt_ & 128) ? strips - 12 : strips;   /* MINI / MW: 18 rows per CTA; BQ: 132 */ \\''')
sub1('''    if (cs == 1) { kf<<<strips_ / wr_, wk * wr_ * 32 + ((opt_ & 4194304) ? 64 : 0) + ((opt_ & 8388608) ? 32 : 0), smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs, osc, 0x10000000u); return; } \\''',
     '''    if (cs == 1) { kf<<<strips_ / wr_, wk * wr_ * 32 + ((opt_ & 4194304) ? 64 : 0) + ((opt_ & 8388608) ? 32 : 0) + ((opt_ & 128) ? 32 : 0), smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs, osc, 0x10000000u); return; } \\''')
sub1('''    TORCH_CHECK(strips_ % wr_ == 0, "rd: strips % WR");                                                              \\''',
     '''    TORCH_CHECK(strips_ % wr_ == 0, "rd: strips % WR");                                                              \\
    TORCH_CHECK(!(opt_ & 128) || (strips == 144 && KB == 128 && (int)KB / (cs * wk) == kuc), "rd BQ: qkv 144 strips");  \\''')

# host: units / plans for BQ candidates, dispatch
sub1('''def decode_units(units, base, N, K):''',
     '''def bq_pieces(KB=128):
    """BQ: CTA c (< 132) -> (extra strip 132 + c % 12, first k-block, length) of its piece (11 pieces per strip)."""
    return [(132 + c % 12, ((c // 12) * KB) // 11, (((c // 12) + 1) * KB) // 11 - ((c // 12) * KB) // 11) for c in range(132)]


def bq_build(comp, rows, cols, hb, lb, WK, KB, plan_main):
    """BQ units ([KU][132 WK] main, then [132 WK] extra) and plan (main records, 32 extra records per CTA, FP32
    scratch [12][16][8], counters [12])."""
    KU = KB // WK
    u = comp["units"]
    main = u[:132].view(132, 1, 1, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, 132 * WK, 1536)
    extra = torch.zeros(132 * WK, 1536, dtype=torch.uint8, device=u.device)
    pcs = bq_pieces(KB)
    for c, (s, k0, ln) in enumerate(pcs):
        assert ln <= WK
        extra[c * WK:c * WK + ln] = u[s, k0:k0 + ln]
    units = torch.cat([main.flatten(), extra.flatten()]).contiguous()
    xr = torch.full((132, 32), -1, dtype=torch.int64)
    cnt = [0] * 132
    sel = (rows >= 132 * 16).nonzero().flatten().tolist()
    for i in sel:
        r, k = int(rows[i]), int(cols[i])
        s, kb = r // 16, k // 64
        p = next(q for q in range(11) if ((q * KB) // 11) <= kb < (((q + 1) * KB) // 11))
        c = p * 12 + (s - 132)
        assert pcs[c][0] == s and cnt[c] < 32, ("BQ: more than 32 escape records in a piece", c)
        rec = (r % 16) | ((k - pcs[c][1] * 64) << 4) | (int(hb[i]) << 14) | (int(lb[i]) << 22)
        xr[c, cnt[c]] = rec
        cnt[c] += 1
    xr = torch.where(xr >= 2**31, xr - 2**32, xr).to(torch.int32)
    plan = torch.cat([plan_main.flatten().cpu().to(torch.int32), xr.flatten(), torch.zeros(12 * 256 * 2 + 16, dtype=torch.int32)])
    return units, plan.contiguous().to(u.device)


def decode_units(units, base, N, K):''')
# prepare: BQ candidates (after the regular rd plan for the same candidate key is built, replace it)
sub1('''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 23) & 1 and not (ch[5] >> 27) & 1:   # VE records''',
     '''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 24) & 1:   # BQ: 132 CTAs, extra-strip pieces
                          assert name == "qkv_gate" and not sliced and WK_ == 16 and CS_ == 1 and WR_ == 1 and S == 144
                          ka2_ = rv_[0] < 132 * 16
                          pm_ = plan_rd_ve(132, KB, WK_, CS_, rv_[0][ka2_], rv_[1][ka2_], rv_[2][ka2_], rv_[3][ka2_], 1, by_unit=bool((ch[5] >> 43) & 1))
                          bu_, bp_ = bq_build(comp_, rv_[0], rv_[1], rv_[2], rv_[3], WK_, KB, pm_)
                          st[uk + "_bq"] = bu_
                          st["plans"][key] = bp_
                      elif ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 23) & 1 and not (ch[5] >> 27) & 1:   # VE records''')
sub1('''        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + sfa], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''',
     '''        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + sfa + ("_bq" if (d9 >> 24) & 1 else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''')

# candidates: BQ twins of the SWE qkv m=1 / m=8 bases (OB 1: one CTA per SM), plus the OB-1 non-BQ control
k0 = src.index("\nCANDS = {")
e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
SWE_BASE = 137447342197
B1 = SWE_BASE & ~4                                   # OB 1 (one CTA per SM)
B1C3 = (B1 & ~(3 << 3)) | (3 << 3)                   # CP 3: one more cp.async unit in flight per warp
new_codes = [B1, B1 | BQB, B1C3 | BQB, B1 | BQB | (1 << 53), B1 | BQB | (1 << 52) | (1 << 53)]
if '--swe-min' in sys.argv:   # H200 v133bq: only SWE BQ UN2+LEAN was competitive (m=1 tie); drop the rest
    new_codes = [B1 | BQB | (1 << 52) | (1 << 53)]
ST2_CODES = [B1 | BQB | (1 << 52) | (1 << 53)]   # (1, 2, 16, 1): ST 2 (H100: better cold, worse warm)
if '--no-st2' in sys.argv:
    ST2_CODES = []
U2L = (1 << 52) | (1 << 53)
if '--vebq' in sys.argv:   # BQ of the VE picks (H100: neutral vs the picks; off by default)
    for vb in (8389221, 8389349):
        new_codes += [(vb & ~4) | BQB | U2L, (vb & ~4) | BQB | (1 << 53)]
if '--drop-twins' in sys.argv:   # drop the ALN / ROT / PEEL twins (bits 55-57) from CANDS (code stays) for size
    pass
newe = [f'RDX(1, 1, 16, 1, 8, {c})' for c in new_codes]
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(e for e in newe if e not in xl.group(0)), 1)
k0 = src.index("\nCANDS = {")
e0 = src.index("\n}\n", k0)
if '--drop-twins' in sys.argv:
    for key in list(cd):
        cd[key] = [c for c in cd[key] if not (c[0] == 'rd' and len(c) > 5 and (c[5] >> 55) & 7)]
    xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
    ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
    keep = ' '.join(f'RDX({e[0]}, {e[1]}, {e[2]}, {e[3]}, {e[4]}, {e[5]})' for e in ents if not (int(e[5]) >> 55) & 7)
    src = src.replace(xl.group(0), '#define RD_XLIST ' + keep, 1)
    k0 = src.index("\nCANDS = {")
    e0 = src.index("\n}\n", k0)
M16 = [B1 | BQB | U2L, B1 | BQB | (1 << 53)]   # (2, 1, 16, 1): MT 2, WK 16, CS 1 (CP 3 tested: worse cold)
if '--no-m16' in sys.argv:   # H200 v133bq: BQ2 at m=16 lost by 1.0 us
    M16 = []
src = src.replace(re.search(r'^#define RD_XLIST (.*)$', src, re.M).group(0), re.search(r'^#define RD_XLIST (.*)$', src, re.M).group(0) + ' ' + ' '.join(f'RDX(2, 1, 16, 1, 8, {c})' for c in M16) if M16 else re.search(r'^#define RD_XLIST (.*)$', src, re.M).group(0), 1)
k0 = src.index("\nCANDS = {")
e0 = src.index("\n}\n", k0)
for c in M16:
    ch = ('rd', 2, 1, 16, 1, c)
    if ch not in cd[('qkv_gate', 16)]:
        cd[('qkv_gate', 16)] = list(cd[('qkv_gate', 16)]) + [ch]
for key in (('qkv_gate', 1), ('qkv_gate', 8)):
    for c in new_codes:
        ch = ('rd', 1, 1, 16, 1, c)
        if ch not in cd[key]:
            cd[key] = list(cd[key]) + [ch]
src = src.replace(re.search(r'^#define RD_XLIST (.*)$', src, re.M).group(0), re.search(r'^#define RD_XLIST (.*)$', src, re.M).group(0) + ' ' + ' '.join(f'RDX(1, 2, 16, 1, 8, {c})' for c in ST2_CODES), 1)
k0 = src.index("\nCANDS = {")
e0 = src.index("\n}\n", k0)
for key in (('qkv_gate', 1), ('qkv_gate', 8)):
    for c in ST2_CODES:
        ch = ('rd', 1, 2, 16, 1, c)
        if ch not in cd[key]:
            cd[key] = list(cd[key]) + [ch]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; BQ codes', new_codes)
