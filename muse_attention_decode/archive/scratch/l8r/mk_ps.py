# v501x = v499 + decode-sliding warp-pair split (attn_kernel template flag PS, host bit 49, Python SLIDE_PS): the two warp pairs
# own alternate 64-key tiles (pair p: tiles p, p + 2, ...; 2 ring slots each, STAGES 4), every warp processes all 64 keys of its
# head per tile (tile_l1<4>), the pair syncs on its own cp.async groups + a 64-thread barrier; the WPR = 2 merge is unchanged.
src = open("sub_v499.py").read()
def rep(a, b, cnt=1):
    global src
    assert src.count(a) == cnt, (a[:100], src.count(a))
    src = src.replace(a, b)
rep('muse_attn_v499', 'muse_attn_v501x', src.count('muse_attn_v499'))
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false>   // STAGES: tile ring depth (STAGES - 1 tiles of gathers in flight); TCM: tensor-core merge;\n// ONEH:",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false, bool PS = false>   // STAGES: tile ring depth (STAGES - 1 tiles of gathers in flight); TCM: tensor-core merge;\n// PS: (L 1 sliding, STAGES 4) two warp pairs own alternate tiles and two ring slots each, all 64 keys of their head per tile\n// ONEH:")
# patch_new covers the 4 prologue tiles under PS
# per-pair gathers (64 threads, 8 tokens each) and per-pair entry loads
rep("""  // the new rows of the first STAGES - 1 tiles, gathered before the prologue produced them
  auto patch_new = [&]() {""", """  // PS: pair (warp >> 1) gathers its own tiles with its 64 threads: chunk pt & 7 of tokens (pt >> 3) + 8k, k < 8
  auto issue_gather_ps = [&](int tl, bool with_new) {
    if (tl >= ntiles) return;
    const int pos0 = p0 + tl * TILE, pt = tid & 63, fcp = pt & 7;
    const int* er = idxr + (tl % (2 * STAGES)) * TILE;
    uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
    const bool whole = psh == 0 && pos0 + TILE <= min(s, maxpos);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      const int tk = (pt >> 3) + 8 * k, pos = pos0 + tk;
      const int pg = er[4 * (tk & 15) + (tk >> 4)];
      uint8_t* d = dst + tk * 256 + ((fcp ^ swz(tk)) << 4);
      if (whole || (pos < s && pos < maxpos && pg >= 0)) {
        const long long row = ((long long)pg << psh) + (pos & page_mask);
        cp_async16f(smem_u32(d), kbase + row * row_bytes + fcp * 16);
        cp_async16f(smem_u32(d + 128), vbase + row * row_bytes + fcp * 16);
      } else if (pos >= s && pos < s + L && pos < p1) {
        if (with_new) {
          *reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fcp];
          *reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fcp];
        }
      } else {
        *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(d + 128) = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto issue_idx_ps = [&](int tl) {   // the pair's thread pt loads token pt's entry of tile tl
    const int pt = tid & 63;
    if (tl < ntiles) {
      const int pos = p0 + tl * TILE + pt;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * STAGES)) * TILE + 4 * (pt & 15) + (pt >> 4)), ptab + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
    }
  };
  // the new rows of the first STAGES - 1 tiles, gathered before the prologue produced them
  auto patch_new = [&]() {""")
rep("""  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }""",
    """  if constexpr (PS) {   // pair 0: tiles 0, 2; pair 1: tile 1 (slot 3 = tile 3 holds the staged query rows until the query prep)
    issue_gather_ps(warp >> 1, false); cp_commit();
    if ((warp >> 1) == 0) { issue_gather_ps(2, false); cp_commit(); }
  } else
  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }""")
rep("""  csync();
  if (has_new) patch_new();
""", """  csync();
  if (has_new) patch_new();
  if (PS && has_new) csync();   // the patched rows -> both pairs (the loop syncs only within a pair)
  if (PS && (warp >> 1) == 1) { issue_gather_ps(3, true); cp_commit(); }   // pair 1's second tile, now that slot 3 is free
""")
rep("""  if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {
    cp_wait<0>();
    __syncthreads();""", """  if constexpr (PS) {
    const int pr = warp >> 1;
    #pragma unroll 1
    for (int it = pr; it < ntiles; it += 2) {
      cp_wait<1>();               // this thread's copies of tile it (its newer tile may still fly)
      named_bar(1 + pr, 64);      // the pair's copies of tile it are visible to both warps
      const uint8_t* tile = tiles + (it % STAGES) * TILE * 256;
      const int pos0 = p0 + it * TILE;
      const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
      tile_l1<4>(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 0, g, t);
      named_bar(1 + pr, 64);      // both warps are done with the slot
      if (it + 8 < ntiles) issue_idx_ps(it + 8);
      issue_gather_ps(it + 4, true);   // the pair's tile it + 4 into the freed slot
      cp_commit();
    }
  } else
  if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {
    cp_wait<0>();
    __syncthreads();""")
# the epilogue's "if (!(L == 1 && ...)) __syncthreads()" is ONEH-only; the generic L = 1 merge starts with csync()? check below
# host: PS instances + ring depth 4
rep("  const int l1st = (pt_prefetch & 8192) ? 2 : (pt_prefetch & 1024) ? 3 : ((pt_prefetch & 1073741824) ? 5 : STAGES);",
    "  const int l1st = ((pt_prefetch >> 49) & 1) ? 4 : (pt_prefetch & 8192) ? 2 : (pt_prefetch & 1024) ? 3 : ((pt_prefetch & 1073741824) ? 5 : STAGES);")
rep("""  if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1>;   // decode32 sliding, 2 stages""",
    """  if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1>;   // decode32 sliding, 2 stages
  if (((pt_prefetch >> 49) & 1) && tcm && !(pt_prefetch & 4194304) && fx1 && C == 8) kern = attn_kernel<1, 4, true, false, false, false, false, 8, 1, false, true>;   // decode16 sliding, warp-pair split
  if (((pt_prefetch >> 49) & 1) && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 4, true, false, false, false, false, 7, 1, false, true>;   // decode32 sliding, warp-pair split""")
rep("SLIDE_ST2 = (32,)       # decode16/32 sliding: 2-stage tile ring for these batch sizes (bit 13)",
    "SLIDE_ST2 = (32,)       # decode16/32 sliding: 2-stage tile ring for these batch sizes (bit 13)\n"
    "SLIDE_PS = ()           # decode16/32 sliding: warp-pair split (two pairs, own tiles and slots, 4-stage ring) for these batches (bit 49)")
rep("""                  | (1024 if (length == 1 and cfg["window"] and batch in SLIDE_ST3 and page == 1 and hkv == 2 and cfg["rope_theta"] and not oneh) else 0)""",
    """                  | (1024 if (length == 1 and cfg["window"] and batch in SLIDE_ST3 and batch not in SLIDE_PS and page == 1 and hkv == 2 and cfg["rope_theta"] and not oneh) else 0)
                  | ((1 << 49) if (length == 1 and cfg["window"] and batch in SLIDE_PS and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)""")
rep("""                  | (8192 if (length == 1 and cfg["window"] and batch in SLIDE_ST2 and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)""",
    """                  | (8192 if (length == 1 and cfg["window"] and batch in SLIDE_ST2 and batch not in SLIDE_PS and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)""")
open("scratch/l8r/sub_v501x.py", "w").write(src)
print("ok", len(src))
