# p340 (on v339): DYN instance of attn_kernel for q_len 1 full attention with batches (flag bit 28): CTA q of a request
# first takes its static run of NS tiles (positions known before the length: the prologue's entries fly as before), then
# tiles of the request's dynamic pool [Q NS, T) claimed one per iteration through a per-request atomic, 6 ahead (one
# iteration hides the atomic, five the page-table entries); thread 0 passes them through an 8-entry ring; the CTA whose
# claim comes back empty last resets the pool counters. No sorted mode. Merge unchanged.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, anchor=None, start=0):
    global s
    st = s.index(anchor) if anchor else start
    i = s.index(old, st)
    s = s[:i] + new + s[i + len(old):]
A = "attn_kernel(Params p, int chunk) {"
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, bool DYN = false>")
# tile positions for DYN (before issue_idx)
rep("""  auto issue_idx = [&](int tl) {
    if (tl < ntiles && tid < TILE) {
      const int pos = p0 + tl * TILE + tid;""", """  // DYN: tiles of the CTA's static run (index < nstat, at least the 6 the prologue requests) at p0 + 64 index, then
  // the claimed tiles of the request's pool through the ring (-1: none left)
  int* dring = reinterpret_cast<int*>(newkv + L * 256 + 24);
  int nstat = 6;
  auto tpos = [&](int tl) -> int {
    if (tl < 6 || tl < nstat) return p0 + tl * TILE;
    const int id = dring[tl & 7];
    return id < 0 ? -1 : id * TILE;
  };
  auto issue_idx = [&](int tl) {
    if constexpr (DYN) {
      const int tp = tpos(tl);
      if (tp >= 0 && tid < TILE) {
        const int pos = tp + tid;
        const bool ok = pos < maxpos;
        cp_async4(smem_u32(idxr + (tl % (2 * STAGES)) * TILE + 4 * (tid & 15) + (tid >> 4)), ptab + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
      }
      return;
    }
    if (tl < ntiles && tid < TILE) {
      const int pos = p0 + tl * TILE + tid;""", A)
rep("""    if (ONEH) { issue_gather1(tl, with_new); return; }
    if (tl >= ntiles) return;
    const int pos0 = p0 + tl * TILE;""", """    if (ONEH) { issue_gather1(tl, with_new); return; }
    int pos0;
    if constexpr (DYN) {
      pos0 = tpos(tl);
      if (pos0 < 0) return;
    } else {
      if (tl >= ntiles) return;
      pos0 = p0 + tl * TILE;
    }""", A)
# after the length: the request's tiles, this CTA's static count, keys bound
rep("""  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }""", """  const int Tdyn = (s + L + TILE - 1) / TILE, NSd = chunk / TILE;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
    if constexpr (DYN) {
      nstat = max(6, min(NSd, Tdyn - q * NSd));
      p1 = s + L;
    }
  }""", A)
rep("""      if (p1 == s + L) {  // the CTA holding the request's last key stores the new rows""",
    """      if (DYN ? q == 0 : p1 == s + L) {  // the CTA holding the request's last key stores the new rows""", A)
# the DYN main loop
rep("""  } else
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {
    cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled""", """  } else if constexpr (DYN && L == 1) {
    int* dync = p.counter + p.B * p.Hkv * C + 2 * (b * p.ngrp + grp);   // [claims, finished claimers] of the request
    int tkt = 0;
    bool claimed = false, ended = false;
    #pragma unroll 1
    for (int it = 0; ; it++) {
      cp_wait<STAGES - 2>();
      csync();   // tile it landed; ring entries up to it + 5 visible
      const int tp = tpos(it);
      if (tp < 0) break;
      if (tid == 0 && !ended && it + 6 >= nstat) { tkt = atomicAdd(dync, 1); claimed = true; }
      issue_gather(it + STAGES - 1, true);
      issue_idx(it + 2 * STAGES - 1);
      cp_commit();
      const bool need_mask = (tp + TILE > safe_hi) || (tp < safe_lo);
      tile_l1(tiles + (it % STAGES) * TILE * 256, tp, 0, p1, need_mask, qb, a1, cs, h, 32 * (warp >> 1), g, t);
      if (tid == 0 && it + 6 >= nstat) {   // index it + 6: the claimed pool tile (or none left)
        int id = -1;
        if (claimed) {
          claimed = false;
          id = nparts * NSd + tkt;
          if (id >= Tdyn) {
            id = -1;
            ended = true;
            if (atomicAdd(dync + 1, 1) == nparts - 1) { dync[0] = 0; dync[1] = 0; }   // every CTA has stopped claiming
          }
        }
        dring[(it + 6) & 7] = id;
      }
    }
  } else
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {
    cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled""", A)
# host: instance + sortn off
rep("""  if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full""",
    """  if (l1st == 3 && window == 0 && (pt_prefetch & 268435456)) {   // q_len 1 full attention, dynamic tile pools (bit 28)
    kern = tcm ? attn_kernel<1, 3, true, false, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, false, true>;
    cfg.blockDim = dim3(NTHR, 1, 1);
  }
  if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full""")
rep("""    p.sortn = (L == 1 && window == 0 && (pt_prefetch & 8388608) && n >= 2048""", """    p.sortn = (L == 1 && window == 0 && (pt_prefetch & 8388608) && !(pt_prefetch & 268435456) && n >= 2048""")
# python
rep("""        counter = torch.zeros(batch * hkv * C, dtype=torch.int32, device=dev)""",
    """        counter = torch.zeros(batch * hkv * C + 2 * batch * ngrp, dtype=torch.int32, device=dev)""")
rep("""    chunk = -(-max_pages * page // (K * C)) if not cfg["window"] else 0""",
    """    chunk = -(-max_pages * page // (K * C)) if not cfg["window"] else 0
    dyn = length == 1 and not cfg["window"] and batch > 1 and DYN_FULL and K * C > 1
    if dyn:   # static run of NS tiles per CTA, the rest of each request from its pool
        chunk = 64 * max(6, int(DYN_FRAC * max_pages * page / (64 * K * C)))""")
rep("""                  | (4194304 if oneh else 0),""", """                  | (4194304 if oneh else 0)
                  | (268435456 if dyn else 0),""")
rep("""HIDDEN_SORT = True""", """DYN_FULL = 1           # q_len 1 full attention, batch > 1: static runs + per-request dynamic tile pools (flag bit 28)
DYN_FRAC = 0.65         # ... share of the longest request's tiles taken statically
HIDDEN_SORT = True""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v340"', s)
open(dst, "w").write(s)
print("ok")
