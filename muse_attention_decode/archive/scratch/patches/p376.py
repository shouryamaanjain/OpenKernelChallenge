# p376 (on v373): decode1 full (attn_kernel D1F) dynamic tail. CTA q takes static tiles q*T0 .. q*T0+T0-1 (T0 = 90% of the
# page-table width per CTA, >= 5 = the prologue's entry look-ahead), then pool tiles [T0*nparts, NT) claimed with a 64-bit
# counter: every CTA makes exactly DCLAIM claims per launch (unused ones added at the end), so old % (DCLAIM*nparts) is the
# launch-local claim index and the counter never needs a reset. Claims run ~7 tiles ahead (latency hidden); claimed tiles
# are processed in claim order, validity is monotonic, so no claimed tile is skipped.
import sys, re
src_path, dst_path, mod = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path).read()
a = src.index('__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {')
b = src.index('__global__', a + 100)
k = src[a:b]
def rep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (old, n)
    k = k.replace(old, new)
rep('''  const size_t tok0 = (size_t)b * L;

  // ---- 1. independent loads''', '''  const size_t tok0 = (size_t)b * L;
  constexpr int DCLAIM = 8;
  const int T0 = D1F ? (p.max_pages * 9 / 10) / (TILE * nparts) : 0;   // static tiles per CTA (D1F dynamic tail)
  const bool dyn = D1F && T0 >= 2 * STAGES - 1;
  unsigned long long* cctr = reinterpret_cast<unsigned long long*>(p.counter + 64);
  __shared__ int sgt[16];   // claimed global tile of local tile tl (tl & 15), -1: none
  unsigned long long clp0 = 0, clp1 = 0, clp2 = 0;
  int nclaimed = 0;
  if (dyn && tid == 96) { clp0 = atomicAdd(cctr, 1ull); clp1 = atomicAdd(cctr, 1ull); clp2 = atomicAdd(cctr, 1ull); nclaimed = 3; }

  // ---- 1. independent loads''')
rep('''  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {''', '''  int p0, p1 = 0, ntiles;
  if (dyn) {
    p0 = 0;
    ntiles = 1 << 30;   // the loop stops at the first local tile without keys
  } else if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {''')
rep('''  const int maxpos = p.max_pages << psh;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);''', '''  const int maxpos = p.max_pages << psh;
  auto gpos = [&](int tl) -> int {   // first position of local tile tl (dyn: static or claimed global tile; none: past everything)
    if (!dyn) return p0 + tl * TILE;
    if (tl < T0) return (q * T0 + tl) * TILE;
    const int gt = sgt[tl & 15];
    return gt >= 0 ? gt * TILE : 0x3fffff00;
  };
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);''')
rep('''    if (tl < ntiles && tid < TILE) {
      const int pos = p0 + tl * TILE + tid;
      const bool ok = pos < maxpos;''', '''    if (tl < ntiles && tid < TILE) {
      const int pos = gpos(tl) + tid;
      const bool ok = pos < maxpos;''')
rep('''    if (tl >= ntiles) return;
    const int pos0 = p0 + tl * TILE;
    const int4 r4''', '''    if (tl >= ntiles) return;
    const int pos0 = gpos(tl);
    const int4 r4''')
rep('''        const int tk = ftk + 16 * k, pos = p0 + tl * TILE + tk;''', '''        const int tk = ftk + 16 * k, pos = gpos(tl) + tk;''')
rep('''  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;''', '''  if (dyn) {
    p1 = s + L;
  } else if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  const int ntg = (s + L + TILE - 1) / TILE, pool0 = T0 * nparts;   // dyn: the request's tiles, the pool's first
  auto claim_tile = [&](unsigned long long c) -> int {
    const int kk = (int)(c % (unsigned long long)(DCLAIM * nparts));
    return pool0 + kk < ntg ? pool0 + kk : -1;
  };
  if (dyn && tid == 96) { sgt[T0 & 15] = claim_tile(clp0); sgt[(T0 + 1) & 15] = claim_tile(clp1); sgt[(T0 + 2) & 15] = claim_tile(clp2); }''')
rep('''      if (p1 == s + L) {  // the CTA holding the request's last key stores the new rows''', '''      if (dyn ? q == 0 : p1 == s + L) {  // the CTA holding the request's last key stores the new rows (dyn: CTA 0)''')
rep('''  if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {''', '''  unsigned long long clpend = 0;
  bool hasp = false;
  if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {''')
rep('''  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {
    cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled''', '''  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {
    cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled
    if (dyn && gpos(it) >= s + L) break;   // no keys left (claims are in order, their validity monotonic)''')
rep('''    const uint8_t* tile = tiles + (it % STAGES) * TILE * 256;
    const int pos0 = p0 + it * TILE;''', '''    const uint8_t* tile = tiles + (it % STAGES) * TILE * 256;
    const int pos0 = gpos(it);''')
# claims at the end of each iteration (thread 96): store the pending one (local tile it + 6), issue the next (it + 7)
rep('''      #pragma unroll 1
      for (int c32 = 0; c32 < TILE / 32; c32++)
        chunk_l8(tile, 32 * c32, pos0, p0, p1, need_mask, s, p.window, qa, a8, cs, h, 2 * (warp >> 1), g, t);
    }
  }''', '''      #pragma unroll 1
      for (int c32 = 0; c32 < TILE / 32; c32++)
        chunk_l8(tile, 32 * c32, pos0, p0, p1, need_mask, s, p.window, qa, a8, cs, h, 2 * (warp >> 1), g, t);
    }
    if (dyn && tid == 96) {
      if (it + 6 >= T0 + 3) { sgt[(it + 6) & 15] = hasp ? claim_tile(clpend) : -1; hasp = false; }   // -1: claims exhausted
      if (it + 7 >= T0 + 3 && nclaimed < DCLAIM) { clpend = atomicAdd(cctr, 1ull); ++nclaimed; hasp = true; }
    }
  }
  if (dyn && tid == 96 && nclaimed < DCLAIM) atomicAdd(cctr, (unsigned long long)(DCLAIM - nclaimed));   // exactly DCLAIM per CTA''')
src = src[:a] + k + src[b:]
old = "        counter = torch.zeros(batch * hkv * C, dtype=torch.int32, device=dev)"
assert src.count(old) == 1
src = src.replace(old, "        counter = torch.zeros(batch * hkv * C + 128, dtype=torch.int32, device=dev)   # + the D1F claim counter at int 64")
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
