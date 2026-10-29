# v322 = base + decode1 sliding (D1S) gathers K before V: the prologue issues both tiles' K rows as one cp.async group,
# then their V rows as the next; the warps run Q.K^T once K landed (cp_wait<1> + barrier) and wait for V only before P.V
# (cp_wait<0> + barrier inside tile_l1<.., KVSPLIT>): the score/softmax work overlaps the V rows' arrival.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)
# tile_l1: optional K/V split (all 4 warps call it; act = this warp has a tile)
rep("""template <int NM = 2>   // m-tiles of 16 keys
DEVI void tile_l1(const uint8_t* tile, int pos0, int v0, int v1, bool need_mask, const uint32_t (&qb)[4][2],
                  Acc1& A, float cs, int h, int key_off, int g, int t) {
  float s[NM][4];
  #pragma unroll
  for (int mi = 0; mi < NM; mi++) {""", """template <int NM = 2, bool KVSPLIT = false>   // m-tiles of 16 keys; KVSPLIT: V rows still landing (see the D1S path)
DEVI void tile_l1(const uint8_t* tile, int pos0, int v0, int v1, bool need_mask, const uint32_t (&qb)[4][2],
                  Acc1& A, float cs, int h, int key_off, int g, int t, bool act = true) {
  float s[NM][4];
  if (act)
  #pragma unroll
  for (int mi = 0; mi < NM; mi++) {""")
rep("""  if (need_mask) {
    #pragma unroll
    for (int mi = 0; mi < NM; mi++)
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const int kp = pos0 + key_off + 16 * mi + g + ((e >> 1) << 3);
        if (kp < v0 || kp >= v1) s[mi][e] = -INFINITY;
      }
  }
  float mn[2];""", """  if (KVSPLIT) {   // every warp (also one without a tile): V rows landed everywhere
    cp_wait<0>();
    __syncthreads();
    if (!act) return;
  }
  if (need_mask) {
    #pragma unroll
    for (int mi = 0; mi < NM; mi++)
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const int kp = pos0 + key_off + 16 * mi + g + ((e >> 1) << 3);
        if (kp < v0 || kp >= v1) s[mi][e] = -INFINITY;
      }
  }
  float mn[2];""")
# issue_gather1: K-only / V-only parts
rep("""  auto issue_gather1 = [&](int tl, bool with_new) {
    if (tl >= ntiles) return;""", """  auto issue_gather1 = [&](int tl, bool with_new, int kv = 2) {   // kv: 0 = K rows, 1 = V rows, 2 = both
    if (tl >= ntiles) return;""")
rep("""      if (pos < s && pos < maxpos && pg[k] >= 0) {
        const long long row = ((long long)pg[k] << psh) + (pos & page_mask);
        cp_async16(smem_u32(d), kbase + row * row_bytes + fc1 * 16, 16);
        cp_async16(smem_u32(d + 128), vbase + row * row_bytes + fc1 * 16, 16);
      } else if (pos >= s && pos < s + L && pos < p1) {
        if (with_new) {
          *reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc1];
          *reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc1];
        }
      } else {
        *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(d + 128) = make_uint4(0, 0, 0, 0);
      }""", """      if (pos < s && pos < maxpos && pg[k] >= 0) {
        const long long row = ((long long)pg[k] << psh) + (pos & page_mask);
        if (kv != 1) cp_async16(smem_u32(d), kbase + row * row_bytes + fc1 * 16, 16);
        if (kv != 0) cp_async16(smem_u32(d + 128), vbase + row * row_bytes + fc1 * 16, 16);
      } else if (pos >= s && pos < s + L && pos < p1) {
        if (with_new) {
          if (kv != 1) *reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc1];
          if (kv != 0) *reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc1];
        }
      } else {
        if (kv != 1) *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
        if (kv != 0) *reinterpret_cast<uint4*>(d + 128) = make_uint4(0, 0, 0, 0);
      }""")
# the prologue's gathers: D1S issues K (both tiles) then V (both tiles) as two groups
rep("""  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }""",
"""  if (D1S) {   // K rows of both tiles, then their V rows: Q.K^T can start before the V rows land
    issue_gather1(0, false, 0); issue_gather1(1, false, 0); cp_commit();
    issue_gather1(0, false, 1); issue_gather1(1, false, 1); cp_commit();
  } else for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); }""")
rep("""  if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {
    cp_wait<0>();
    __syncthreads();
    const int tl = warp >> 1;
    if (tl < ntiles) {
      const int pos0 = p0 + tl * TILE;
      const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
      if (ONEH) tile_l1<2>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (warp & 1), g, t);   // tile tl's half
      else tile_l1<4>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 0, g, t);
    }
  } else""", """  if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {
    if (D1S) {   // K rows landed everywhere (the V rows' group may still be in flight: tile_l1 waits for it before P.V)
      cp_wait<1>();
      __syncthreads();
      const int tl = warp >> 1;
      const int pos0 = p0 + tl * TILE;
      const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
      tile_l1<2, true>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (warp & 1), g, t, tl < ntiles);
    } else {
    cp_wait<0>();
    __syncthreads();
    const int tl = warp >> 1;
    if (tl < ntiles) {
      const int pos0 = p0 + tl * TILE;
      const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
      if (ONEH) tile_l1<2>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (warp & 1), g, t);   // tile tl's half
      else tile_l1<4>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 0, g, t);
    }
    }
  } else""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
