# Build scratch/runs31/sub_v115ext.py = sub_v114b + rd EXT (code bit 42 -> OPT 268435456): external escape corrections.
# 4 S extra escape CTAs (blockIdx 0 .. 4S - 1, whole clusters) add, for every escape (row, col, true w, decoded v) and
# token, the exact products w x and -v x into a zeroed FP32 buffer [N][8 MT] (red.add), then count themselves done on a
# flag. Main CTAs (blockIdx - 4S) run the escape-free loop (code bit 27); warp 0 of each output-owning CTA (rank 0)
# fetches its 16 rows x 8 MT corrections into smem from mid-loop on (once the flag reads 4S), re-zeroes them and counts
# itself consumed (atomic issued there, its result only read at the end); the epilogue adds the corrections before the
# BF16 store; the last consumer resets flag and counter for the next call. Control block (rd esc pointer): [0] flag,
# [1] consumed, [2] escapes, [3] escape CTAs, [4] mpad, [5..7] 0, records (row | col << 13, w | v << 16), FP32 buffer.
import ast
src = open('scratch/runs31/sub_v114b.py').read()
src = src.replace('load_inline("muse_proj_v114b"', 'load_inline("muse_proj_v115ext"', 1)
assert 'muse_proj_v115ext' in src
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:90])
    src = src.replace(old, new)
rep('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 38) & 1) << 24) |',
    '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 42) & 1) << 28) | (int)(((c >> 38) & 1) << 24) |')
# --- escape-CTA work (device function before the kern template)
KHEAD = 'template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>\n__global__'
rep(KHEAD, r'''// EXT escape CTAs: for every escape (row, col, true w, decoded v) and token t, the two exact products w x and -v x go
// into the FP32 buffer [N][mpad] (red.add); each escape CTA then counts itself done on the flag (ctl[0]).
DEV void ext_escapes(uint32_t* ctl, const __nv_bfloat16* __restrict__ x, int m, int K, int E) {
  const int ne = (int)__ldcg(ctl + 2), mpad = (int)__ldcg(ctl + 4);
  const uint32_t* rec = ctl + 8;
  float* buf = (float*)(ctl + ((8 + 2 * ne + 3) & ~3));
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ne; i += E * blockDim.x) {
    const uint32_t a = __ldg(rec + 2 * i), b = __ldg(rec + 2 * i + 1);
    const int row = (int)(a & 8191u), col = (int)(a >> 13);
    const float wv = __uint_as_float((b & 0xFFFFu) << 16), vv = __uint_as_float(b & 0xFFFF0000u);
    for (int t = 0; t < m; t++) {
      const float xf = __bfloat162float(x[(size_t)t * K + col]);
      atomicAdd(buf + (size_t)row * mpad + t, wv * xf);
      atomicAdd(buf + (size_t)row * mpad + t, -vv * xf);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) { __threadfence(); atomicAdd(ctl, 1u); }
}
''' + KHEAD)
# --- kernel body: role split + shifted block / grid indices
s0 = src.index(KHEAD)
body_open = src.index('{', src.index('int rs = 0)', s0))
depth, i = 0, body_open
while True:
    c = src[i]
    if c == '{': depth += 1
    elif c == '}':
        depth -= 1
        if depth == 0: break
    i += 1
body = src[body_open + 1:i]
assert body.count('return;') == 0
body = body.replace('blockIdx.x', 'bidx_').replace('gridDim.x', 'gdim_')
pre = r'''
  constexpr bool EXT_ = (OPT & 268435456) != 0;     // code bit 42: external escape corrections (escape-free main loop)
  constexpr int EXT_E = EXT_ ? 4 * S : 0;            // escape CTAs (whole clusters) at blockIdx 0 .. EXT_E - 1
  static_assert(!EXT_ || ((OPT & 1024) && !(OPT & 4) && RT == 1 && WR <= 2 && MT <= 2 && !(OPT & 2097152) && !(OPT & 4194304) &&
                          !(OPT & 8388608) && !(OPT & (2048 | 16384))), "EXT: escape-free plain rd (no owner split, MINI, MW, SWE, F11)");
  uint32_t* ctl_ = const_cast<uint32_t*>(esc);
  if constexpr (EXT_) {
    if ((int)blockIdx.x < EXT_E) { ext_escapes(ctl_, x, m, K, EXT_E); return; }
  }
  const int bidx_ = (int)blockIdx.x - EXT_E, gdim_ = (int)gridDim.x - EXT_E;
'''
src = src[:body_open + 1] + pre + body + src[i:]
# record-word loads and the probe wait are skipped with EXT
rep('  if constexpr (!LATE_ESC && !ERI_REC && !ED && !EH && !FX && !RS && !SWE) { if (lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }',
    '  if constexpr (!LATE_ESC && !ERI_REC && !ED && !EH && !FX && !RS && !SWE && !EXT_) { if (lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }')
rep('  if constexpr (LATE_ESC && !ERI_REC && !ED && !EH && !FX && !RS && !SWE) { if (lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }',
    '  if constexpr (LATE_ESC && !ERI_REC && !ED && !EH && !FX && !RS && !SWE && !EXT_) { if (lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }')
rep('  if constexpr (!F11 && (OPT & 8192) && (OPT & 1024)) {', '  if constexpr (!F11 && (OPT & 8192) && (OPT & 1024) && !EXT_) {')
# fetch lambda before the step lambda
rep('  auto step = [&](const int s, const int n) {\n    uint32_t b[MT][8];', r'''  // EXT: warp 0 of an output-owning CTA fetches its corrections into smem once the escape CTAs are done
  __shared__ float4 ext_c[EXT_ ? NI : 1];
  bool ext_got = false;
  uint32_t ext_old = 0u;
  auto ext_fetch = [&](bool block) {
    if constexpr (EXT_) {
      if (warp != 0 || ext_got || rank != 0) return;
      uint32_t f;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(ctl_) : "memory"); } while (block && f < (uint32_t)EXT_E);
      if (f < (uint32_t)EXT_E) return;
      const int ne_ = (int)__ldcg(ctl_ + 2), mpad_ = 8 * MT;
      float* buf_ = (float*)(ctl_ + ((8 + 2 * ne_ + 3) & ~3));
      for (int idx = lane; idx < NI; idx += 32) {
        const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
        float2* pa = (float2*)(buf_ + (size_t)row * mpad_ + tok);
        float2* pb = (float2*)(buf_ + (size_t)(row + 8) * mpad_ + tok);
        const float2 ca = __ldcg(pa), cb = __ldcg(pb);
        ext_c[idx] = make_float4(ca.x, ca.y, cb.x, cb.y);
        __stcg(pa, make_float2(0.f, 0.f)); __stcg(pb, make_float2(0.f, 0.f));
      }
      __syncwarp();
      if (lane == 0) ext_old = atomicAdd(ctl_ + 1, 1u);
      ext_got = true;
    }
  };
  auto step = [&](const int s, const int n) {
    uint32_t b[MT][8];''')
# fetch attempts from mid-loop on; blocking fetch after the loops
rep('''      for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }''',
    '''      for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
      if constexpr (EXT_) { if (2 * (n0 + ST) >= KUC) ext_fetch(false); }''')
rep('''#if defined(RD_PROBE_LATEWAIT) && defined(RD_ER4)
  if constexpr (AB_NOESC && !VE) { if (er.x == 0x7ffffffeu) never(); }   // probe: consume the record word after the loop''',
    '''  if constexpr (EXT_) ext_fetch(true);
#if defined(RD_PROBE_LATEWAIT) && defined(RD_ER4)
  if constexpr (AB_NOESC && !VE) { if (er.x == 0x7ffffffeu) never(); }   // probe: consume the record word after the loop''')
# epilogue: add the corrections before the BF16 store; last consumer resets the flag
rep('''    const int rA = (MINI || MWX) ? (int)rmA : row, rB = (MINI || MWX) ? (int)rmB : row + 8;   // MINI / MW: rows through the host table
    if (tok < m) { out[(size_t)tok * N + rA] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + rB] = __float2bfloat16_rn(v.z); }''',
    '''    const int rA = (MINI || MWX) ? (int)rmA : row, rB = (MINI || MWX) ? (int)rmB : row + 8;   // MINI / MW: rows through the host table
    if constexpr (EXT_) { const float4 c_ = ext_c[idx]; v.x += c_.x; v.y += c_.y; v.z += c_.z; v.w += c_.w; }
    if (tok < m) { out[(size_t)tok * N + rA] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + rB] = __float2bfloat16_rn(v.z); }''')
rep('''#ifdef RD_TL2
    if (idx == 0) rd_tl[bidx_ * 8 + 7] = clock64() - ck1_;
#endif
  }
''', '''#ifdef RD_TL2
    if (idx == 0) rd_tl[bidx_ * 8 + 7] = clock64() - ck1_;
#endif
  }
  if constexpr (EXT_) {
    if (threadIdx.x == 0 && rank == 0 && ext_old == (uint32_t)(gdim_ / S) - 1u) { atomicExch(ctl_ + 1, 0u); atomicExch(ctl_, 0u); }
  }
''')
# launcher: + 4 S escape CTAs
rep("    if (cs == 1) { kf<<<strips_ / wr_, wk * wr_ * 32", "    if (cs == 1) { kf<<<strips_ / wr_ + ((opt_ & 268435456) ? 4 : 0), wk * wr_ * 32")
rep("    lc.gridDim = dim3((unsigned)(strips / wr_ * cs)); lc.blockDim = dim3(wk * wr_ * 32 + ((opt_ & 8388608) ? 32 : 0));",
    "    lc.gridDim = dim3((unsigned)(strips / wr_ * cs + ((opt_ & 268435456) ? 4 * cs : 0))); lc.blockDim = dim3(wk * wr_ * 32 + ((opt_ & 8388608) ? 32 : 0));")
# host plan: control block for EXT codes
rep('''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 23) & 1 and not (ch[5] >> 27) & 1:   # VE records''',
    '''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 42) & 1:   # EXT control block
                          st["plans"][key] = ext_ctl(r_, c_, h_, l_, comp["base"], Sl * 16, ch[1], ch[4]).to(dev)
                      elif ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 23) & 1 and not (ch[5] >> 27) & 1:   # VE records''')
rep('\ndef plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):', '''
def ext_ctl(rows, cols, hb, lb, base, N, MT, CS):
    """rd EXT control block: [flag, consumed, escapes, escape CTAs, mpad, 0, 0, 0], records (row | col << 13, true bf16 |
    decoded bf16 << 16; decoded = sign | window base, true low byte), then the zeroed FP32 buffer [N][8 MT]."""
    ne = int(rows.numel())
    w_ = (hb.long() << 8) | lb.long()
    v_ = (((hb.long() & 0x80) | (int(base) & 0x7F)) << 8) | lb.long()
    rec = torch.stack([rows.long() | (cols.long() << 13), w_ | (v_ << 16)], dim=1).flatten()
    off = (8 + 2 * ne + 3) & ~3
    blk = torch.zeros(off + N * 8 * MT, dtype=torch.int64)
    blk[:5] = torch.tensor([0, 0, ne, 4 * CS, 8 * MT])
    blk[8:8 + 2 * ne] = rec
    return torch.where(blk >= 2**31, blk - 2**32, blk).to(torch.int32).contiguous()

def plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):''')
# candidates: EXT twins of the escape-handling rd picks (escape bits VE / VEP / VEE / SWE / VEI / VEG removed, escape-free
# bit 27 + EXT bit 42 added), with each structure's KUC for the RDX instantiation
ESC_BITS = (1 << 23) | (1 << 22) | (1 << 38) | (1 << 37) | (1 << 33) | (1 << 34)
EXTB = (1 << 27) | (1 << 42)
targets = {
    ('pooler', 1): [((1, 1, 16, 1), 8, 274886296293), ((1, 1, 16, 1), 8, 229)],
    ('pooler', 8): [((1, 1, 16, 1), 8, 274886297829), ((1, 1, 16, 1), 8, 229)],
    ('pooler', 16): [((2, 2, 8, 1), 16, 8388721)],
    ('qkv_gate', 1): [((1, 1, 16, 1), 8, 274886296165), ((1, 1, 16, 1), 8, 137447342197)],
    ('qkv_gate', 8): [((1, 1, 16, 1), 8, 274886296293)],
    ('qkv_gate', 16): [((2, 1, 4, 4), 8, 274886345827)],
    ('o', 1): [((1, 2, 8, 1), 2, 274890490085)],
    ('o', 8): [((1, 2, 8, 1), 2, 274890490085)],
    ('unpooler', 1): [((1, 2, 8, 4), 2, 274890489957)],
    ('unpooler', 8): [((1, 2, 8, 4), 2, 274890489957)],
    ('unpooler', 16): [((2, 2, 4, 1), 16, 274886295601)],
}
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
rdx, added = set(), {}
for key, lst in targets.items():
    for (geo, kuc, code) in lst:
        c = (code & ~ESC_BITS) | EXTB
        assert ((c >> 11) & 3) <= 1, ("WR > 2", key, code)
        ch = ('rd',) + geo + (c,)
        if ch not in cd[key]:
            cd[key] = list(cd[key]) + [ch]
            added.setdefault(key, []).append(c)
        rdx.add(f'RDX({geo[0]}, {geo[1]}, {geo[2]}, {geo[3]}, {kuc}, {c})')
rep('#define RD_XLIST ', '#define RD_XLIST ' + ' '.join(sorted(rdx)) + ' ')
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
open('scratch/runs31/sub_v115ext.py', 'w').write(src)
print(len(src), len(rdx), 'new RDX', added)
